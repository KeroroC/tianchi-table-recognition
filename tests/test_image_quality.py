"""Tests for Layer 1 quality-aware image preprocessing router."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from tests.fixtures_factory import create_synthetic_table_page
from tianchi_table_recognition.image_quality import (
    ImageEnhancementConfig,
    assess_image_quality,
    preprocess_page_image,
)


def test_clean_high_res_table_page_is_not_over_enhanced(tmp_path: Path) -> None:
    page = create_synthetic_table_page(
        tmp_path / "clean_highres.png",
        width=1600,
        height=1200,
        table_rect=(120, 180, 1480, 980),
        header_text="2024 Annual Report",
        footer_text="Page 1",
    )
    with Image.open(page.path) as raw_img:
        original = raw_img.convert("RGB")
    original_arr = np.asarray(original).copy()

    metrics = assess_image_quality(original)
    assert metrics.is_low_resolution is False
    assert metrics.is_low_contrast is False
    assert metrics.has_shadow is False

    processed = preprocess_page_image(original, config=ImageEnhancementConfig())
    assert processed.metadata.enhancement_enabled is True
    assert processed.metadata.operations_applied == ()
    assert processed.metadata.rotation_cw_degrees == 0
    assert processed.metadata.deskew_angle_degrees == 0.0
    assert processed.metadata.scale_factor == 1.0
    assert processed.metadata.shadow_removal_applied is False
    assert processed.metadata.clahe_applied is False
    assert processed.transform.original_width == 1600
    assert processed.transform.processed_width == 1600
    assert np.array_equal(np.asarray(processed.image), original_arr)
    assert np.array_equal(np.asarray(original), original_arr)


def test_auto_corrects_90_and_270_cw_rotations_with_exact_coordinate_mapping(
    tmp_path: Path,
) -> None:
    cases: tuple[tuple[Literal[90, 270], Literal[90, 270]], ...] = ((90, 270), (270, 90))
    for rot_cw, expected_fix in cases:
        page = create_synthetic_table_page(
            tmp_path / f"rot_{rot_cw}.png",
            width=1200,
            height=900,
            table_rect=(120, 180, 1080, 740),
            header_text="Quarterly Financial Table",
            rotate_cw_degrees=rot_cw,
        )
        with Image.open(page.path) as raw_img:
            rotated_input = raw_img.convert("RGB")
        assert rotated_input.size == (900, 1200)

        processed = preprocess_page_image(rotated_input)
        assert processed.metadata.rotation_cw_degrees == expected_fix
        assert processed.image.size == (1200, 900)
        assert f"rotate_cw_{expected_fix}" in processed.metadata.operations_applied

        # Verify table rectangle in upright processed space maps back to original rotated coords
        mapped_orig = processed.transform.map_processed_bbox_to_original(
            page.upright_table_rects[0]
        )
        for got, expected in zip(mapped_orig, page.original_table_rects[0], strict=True):
            assert abs(got - expected) <= 1.0

        # Verify forward mapping of original table rect matches upright table rect
        mapped_proc = processed.transform.map_original_bbox_to_processed(
            page.original_table_rects[0]
        )
        for got, expected in zip(mapped_proc, page.upright_table_rects[0], strict=True):
            assert abs(got - expected) <= 1.0


def test_auto_deskews_tilted_page_and_preserves_coordinate_roundtrip(tmp_path: Path) -> None:
    for skew_deg in (5.0, -4.5):
        page = create_synthetic_table_page(
            tmp_path / f"skew_{skew_deg}.png",
            width=1200,
            height=960,
            table_rect=(140, 200, 1060, 760),
            header_text="Balance Sheet",
            skew_degrees=skew_deg,
        )
        with Image.open(page.path) as raw_img:
            skewed = raw_img.convert("RGB")

        processed = preprocess_page_image(skewed)
        # Generating skew rotates CCW by +skew_deg; deskew rotates CCW by -skew_deg
        assert abs(processed.metadata.deskew_angle_degrees - (-skew_deg)) <= 0.6
        assert any(op.startswith("deskew_") for op in processed.metadata.operations_applied)

        sample_bbox = (160.0, 220.0, 820.0, 610.0)
        orig_bbox = processed.transform.map_processed_bbox_to_original(sample_bbox)
        round_trip = processed.transform.map_original_bbox_to_processed(orig_bbox)
        # Bounding boxes expand slightly under axis-aligned re-enclosure after rotation,
        # so check point-level exact inverse consistency.
        ox, oy = processed.transform.map_processed_point_to_original(400.0, 350.0)
        rx, ry = processed.transform.map_original_point_to_processed(ox, oy)
        assert abs(rx - 400.0) <= 0.05
        assert abs(ry - 350.0) <= 0.05
        assert round_trip[0] <= sample_bbox[0] + 1.0
        assert round_trip[2] >= sample_bbox[2] - 1.0


def test_low_resolution_image_upscales_2x_and_maps_coordinates(tmp_path: Path) -> None:
    page = create_synthetic_table_page(
        tmp_path / "lowres.png",
        width=520,
        height=360,
        table_rect=(40, 70, 480, 310),
        rows=4,
        cols=3,
        font_size=12,
    )
    with Image.open(page.path) as raw_img:
        lowres = raw_img.convert("RGB")

    processed = preprocess_page_image(lowres)
    assert processed.metadata.scale_factor == 2.0
    assert processed.metadata.quality_metrics is not None
    assert processed.metadata.quality_metrics.is_low_resolution is True
    assert processed.image.size == (1040, 720)
    assert "upscale_2x" in processed.metadata.operations_applied

    mapped = processed.transform.map_processed_bbox_to_original((80.0, 140.0, 960.0, 620.0))
    assert mapped == (40.0, 70.0, 480.0, 310.0)


def test_conditional_shadow_removal_and_clahe_improve_degraded_scans(tmp_path: Path) -> None:
    low_contrast_page = create_synthetic_table_page(
        tmp_path / "low_contrast.png",
        width=1200,
        height=900,
        table_rect=(120, 180, 1080, 720),
        low_contrast_range=(120, 195),
    )
    with Image.open(low_contrast_page.path) as raw_lc:
        lc_img = raw_lc.convert("RGB")
    before_lc = assess_image_quality(lc_img)
    assert before_lc.is_low_contrast is True

    proc_lc = preprocess_page_image(lc_img)
    after_lc = assess_image_quality(proc_lc.image)
    assert proc_lc.metadata.clahe_applied is True
    assert "clahe" in proc_lc.metadata.operations_applied
    assert after_lc.fg_bg_contrast > before_lc.fg_bg_contrast + 40.0

    shadow_page = create_synthetic_table_page(
        tmp_path / "shadowed.png",
        width=1200,
        height=900,
        table_rect=(120, 180, 1080, 720),
        shadow_strength=0.48,
    )
    with Image.open(shadow_page.path) as raw_sh:
        sh_img = raw_sh.convert("RGB")
    before_sh = assess_image_quality(sh_img)
    assert before_sh.has_shadow is True

    proc_sh = preprocess_page_image(sh_img)
    after_sh = assess_image_quality(proc_sh.image)
    assert proc_sh.metadata.shadow_removal_applied is True
    assert "shadow_removal" in proc_sh.metadata.operations_applied
    assert after_sh.shadow_range < before_sh.shadow_range * 0.5


def test_combined_rotation_skew_and_lowres_upscale(tmp_path: Path) -> None:
    page = create_synthetic_table_page(
        tmp_path / "combo.png",
        width=600,
        height=450,
        table_rect=(60, 90, 540, 380),
        rows=4,
        cols=3,
        header_text="Combined Degradation",
        rotate_cw_degrees=90,
        skew_degrees=4.0,
        font_size=12,
    )
    with Image.open(page.path) as raw_img:
        combo = raw_img.convert("RGB")

    processed = preprocess_page_image(combo)
    assert processed.metadata.rotation_cw_degrees == 270
    assert abs(processed.metadata.deskew_angle_degrees - (-4.0)) <= 1.0
    assert processed.metadata.scale_factor == 2.0

    # Verify point roundtrip across the full 3-step chain
    px, py = 420.0, 380.0
    ox, oy = processed.transform.map_processed_point_to_original(px, py)
    rx, ry = processed.transform.map_original_point_to_processed(ox, oy)
    assert abs(rx - px) <= 0.1
    assert abs(ry - py) <= 0.1

