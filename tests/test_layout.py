"""Tests for Layer 2 TableRegion layout analysis, cropping, and coordinate mapping."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from tests.fixtures_factory import create_synthetic_table_page
from tianchi_table_recognition.image_quality import preprocess_page_image
from tianchi_table_recognition.layout import LayoutAnalysisConfig, detect_table_regions


def test_detects_single_bordered_table_excluding_header_prose_and_footer(
    tmp_path: Path,
) -> None:
    page = create_synthetic_table_page(
        tmp_path / "noisy_page.png",
        width=1200,
        height=1000,
        table_rect=(140, 260, 1060, 760),
        rows=6,
        cols=4,
        style="grid",
        header_text="CONFIDENTIAL HEADER - DO NOT INCLUDE",
        body_lines=(
            "This introductory paragraph describes the quarterly breakdown.",
            "Please refer to the financial table below for exact figures.",
        ),
        footer_text="Page 1 of 10 - Internal Footer",
    )
    with Image.open(page.path) as raw_img:
        img = raw_img.convert("RGB")

    detected = detect_table_regions(img, config=LayoutAnalysisConfig(margin_px=12))
    assert len(detected) == 1
    region = detected[0].region
    assert region.region_id == "region_0"
    assert region.detection_method == "grid_lines"
    assert region.confidence >= 0.9

    rx1, ry1, rx2, ry2 = region.original_page_bbox
    tx1, ty1, tx2, ty2 = page.original_table_rects[0]
    # Region encompasses the table with margin, while excluding header (y<=62) & footer (y>=936)
    assert rx1 <= tx1 and ry1 <= ty1 and rx2 >= tx2 and ry2 >= ty2
    assert ry1 > 100.0
    assert ry2 < 900.0
    assert detected[0].cropped_image.size == (region.crop_width, region.crop_height)
    assert detected[0].encoded.width == region.crop_width
    assert detected[0].encoded.height == region.crop_height


def test_detects_three_line_table_and_excludes_header_footer(tmp_path: Path) -> None:
    page = create_synthetic_table_page(
        tmp_path / "three_line.png",
        width=1200,
        height=1000,
        table_rect=(150, 240, 1050, 720),
        rows=5,
        cols=4,
        style="three_line",
        header_text="Annual Report Header",
        footer_text="Footer Text",
    )
    with Image.open(page.path) as raw_img:
        img = raw_img.convert("RGB")

    detected = detect_table_regions(img, config=LayoutAnalysisConfig(margin_px=10))
    assert len(detected) == 1
    region = detected[0].region
    assert region.detection_method == "horizontal_rules"
    rx1, ry1, rx2, ry2 = region.original_page_bbox
    tx1, ty1, tx2, ty2 = page.original_table_rects[0]
    assert rx1 <= tx1 and ry1 <= ty1 and rx2 >= tx2 and ry2 >= ty2
    assert ry1 > 100.0
    assert ry2 < 900.0


def test_detects_multiple_stacked_tables_in_top_to_bottom_order(tmp_path: Path) -> None:
    page = create_synthetic_table_page(
        tmp_path / "multi_table.png",
        width=1200,
        height=1200,
        table_rect=(140, 180, 1060, 520),
        rows=4,
        cols=4,
        style="grid",
        second_table_rect=(140, 640, 1060, 1020),
        second_table_rows=5,
        second_table_cols=3,
        second_table_style="three_line",
        header_text="Header",
        footer_text="Footer",
    )
    with Image.open(page.path) as raw_img:
        img = raw_img.convert("RGB")

    detected = detect_table_regions(img, config=LayoutAnalysisConfig(margin_px=8))
    assert len(detected) == 2
    assert [d.region.region_id for d in detected] == ["region_0", "region_1"]
    assert detected[0].region.detection_method == "grid_lines"
    assert detected[1].region.detection_method == "horizontal_rules"
    assert detected[0].region.bbox[3] < detected[1].region.bbox[1]


def test_combined_layer1_enhancement_and_layer2_crop_maps_cell_bbox_to_original(
    tmp_path: Path,
) -> None:
    page = create_synthetic_table_page(
        tmp_path / "rot_lowres_noisy.png",
        width=600,
        height=500,
        table_rect=(80, 140, 520, 380),
        rows=4,
        cols=3,
        style="grid",
        header_text="PAGE HEADER",
        footer_text="PAGE FOOTER",
        rotate_cw_degrees=90,
        font_size=12,
    )
    with Image.open(page.path) as raw_img:
        original = raw_img.convert("RGB")

    processed = preprocess_page_image(original)
    assert processed.metadata.rotation_cw_degrees == 270
    assert processed.metadata.scale_factor == 2.0

    detected = detect_table_regions(
        processed.image,
        transform=processed.transform,
        config=LayoutAnalysisConfig(margin_px=12),
    )
    assert len(detected) == 1
    region = detected[0].region
    assert region.detection_method == "grid_lines"

    ox1, oy1, ox2, oy2 = region.original_page_bbox
    tx1, ty1, tx2, ty2 = page.original_table_rects[0]
    # Original image was 500x600 rotated 90 CW; original_page_bbox encloses original_table_rect
    assert ox1 <= tx1 + 1.0 and oy1 <= ty1 + 1.0
    assert ox2 >= tx2 - 1.0 and oy2 >= ty2 - 1.0
    assert region.crop_width < processed.image.width
    assert region.crop_height < processed.image.height

    # Map a region-local cell bbox [12, 12, 112, 62] back to original rotated page coordinates
    cell_orig = region.map_region_bbox_to_original(
        [12.0, 12.0, 112.0, 62.0],
        processed.transform,
    )
    assert 0.0 <= cell_orig[0] < cell_orig[2] <= float(original.width)
    assert 0.0 <= cell_orig[1] < cell_orig[3] <= float(original.height)


def test_non_table_page_falls_back_safely_to_full_page_region(tmp_path: Path) -> None:
    blank_path = tmp_path / "plain_prose.png"
    img = Image.new("RGB", (800, 600), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 40), "Just a single short title line.", fill=(0, 0, 0))
    img.save(blank_path)

    detected = detect_table_regions(img)
    assert len(detected) == 1
    region = detected[0].region
    assert region.detection_method == "full_page_fallback"
    assert region.bbox == (0.0, 0.0, 800.0, 600.0)
    assert region.original_page_bbox == (0.0, 0.0, 800.0, 600.0)

