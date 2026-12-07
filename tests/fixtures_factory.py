"""Synthetic fixture factory for creating temporary datasets and images."""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pymupdf
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont

from tianchi_table_recognition.models import TableCell, TableGrid


@dataclass(frozen=True)
class SyntheticQuestionRow:
    """Single row to write into a synthetic competition questions workbook."""

    id: str
    file_name: str
    question_type: str
    question: str
    table_hint: str | None
    answer_format: str


def create_synthetic_image(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    color: tuple[int, int, int] = (255, 255, 255),
    label: str = "TABLE",
    image_format: str = "PNG",
) -> Path:
    """Create a real synthetic image file on disk for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, width - 10, height - 10], outline=(0, 0, 0), width=2)
    draw.line([10, 50, width - 10, 50], fill=(0, 0, 0), width=2)
    draw.text((20, 20), label, fill=(0, 0, 0))
    img.save(path, format=image_format)
    return path


def create_synthetic_image_with_exif(
    path: Path,
    *,
    width: int = 200,
    height: int = 100,
    orientation: int = 6,
    image_format: str = "JPEG",
    label: str = "IMG",
) -> Path:
    """Create a PNG, JPEG, or WebP synthetic image with an EXIF Orientation tag."""
    create_synthetic_image(
        path,
        width=width,
        height=height,
        label=label,
        image_format=image_format,
    )
    with Image.open(path) as img:
        exif = img.getexif()
        exif[274] = orientation
        img.save(path, format=image_format, exif=exif)
    return path


def create_synthetic_text_pdf(
    path: Path,
    page_texts: Sequence[str],
    *,
    width_pt: float = 288.0,
    height_pt: float = 144.0,
) -> Path:
    """Create a real multi-page PDF with an embedded native text layer per page."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc: Any = cast(Any, pymupdf).open()
    try:
        for text in page_texts:
            page = doc.new_page(width=width_pt, height=height_pt)
            y = 24.0
            for line in text.splitlines() or [""]:
                page.insert_text((16.0, y), line, fontname="china-s", fontsize=10)
                y += 14.0
        doc.save(path)
    finally:
        doc.close()
    return path


def create_synthetic_scanned_pdf(
    path: Path,
    page_labels: Sequence[str],
    *,
    width_pt: float = 288.0,
    height_pt: float = 144.0,
) -> Path:
    """Create a real multi-page scanned PDF containing only rasterized images (no text layer)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc: Any = cast(Any, pymupdf).open()
    try:
        img_w = max(64, int(round(width_pt * 2)))
        img_h = max(64, int(round(height_pt * 2)))
        for label in page_labels:
            img = Image.new("RGB", (img_w, img_h), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.rectangle([16, 16, img_w - 16, img_h - 16], outline=(0, 0, 0), width=3)
            draw.line([16, 64, img_w - 16, 64], fill=(0, 0, 0), width=2)
            draw.text((28, 30), label, fill=(0, 0, 0))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            page = doc.new_page(width=width_pt, height=height_pt)
            page.insert_image(page.rect, stream=buf.getvalue())
        doc.save(path)
    finally:
        doc.close()
    return path


def write_questions_workbook(
    path: Path,
    rows: list[SyntheticQuestionRow],
    *,
    headers: list[str] | None = None,
) -> Path:
    """Write a synthetic questions Excel workbook with text-formatted IDs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    cols = headers or [
        "id",
        "file_name",
        "question_type",
        "question",
        "table_hint",
        "answer_format",
    ]
    ws.append(cols)
    for row in rows:
        mapping: dict[str, Any] = {
            "id": row.id,
            "file_name": row.file_name,
            "question_type": row.question_type,
            "question": row.question,
            "table_hint": row.table_hint,
            "answer_format": row.answer_format,
        }
        ws.append([mapping.get(col) for col in cols])
        id_cell = ws.cell(row=ws.max_row, column=1)
        id_cell.number_format = "@"
    wb.save(path)
    wb.close()
    return path


def write_submission_template(path: Path, ids: list[str]) -> Path:
    """Write a synthetic submission template Excel workbook."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["id", "answer"])
    for qid in ids:
        ws.append([qid, ""])
        cell = ws.cell(row=ws.max_row, column=1)
        cell.number_format = "@"
    wb.save(path)
    wb.close()
    return path


@dataclass(frozen=True)
class SyntheticTablePageResult:
    """Metadata and ground-truth boxes for a generated synthetic table page image."""

    path: Path
    width: int
    height: int
    upright_width: int
    upright_height: int
    upright_table_rects: tuple[tuple[int, int, int, int], ...]
    original_table_rects: tuple[tuple[float, float, float, float], ...]


def _draw_synthetic_table(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    *,
    rows: int,
    cols: int,
    style: Literal["grid", "three_line", "borderless"],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    prefix: str,
) -> None:
    x1, y1, x2, y2 = rect
    rh = max(24, (y2 - y1) // max(1, rows))
    cw = max(60, (x2 - x1) // max(1, cols))

    if style == "grid":
        for r in range(rows + 1):
            y = y1 + r * rh if r < rows else y2
            draw.line([(x1, y), (x2, y)], fill=(0, 0, 0), width=2)
        for c in range(cols + 1):
            x = x1 + c * cw if c < cols else x2
            draw.line([(x, y1), (x, y2)], fill=(0, 0, 0), width=2)
    elif style == "three_line":
        draw.line([(x1, y1), (x2, y1)], fill=(0, 0, 0), width=3)
        draw.line([(x1, y1 + rh), (x2, y1 + rh)], fill=(0, 0, 0), width=2)
        draw.line([(x1, y2), (x2, y2)], fill=(0, 0, 0), width=3)

    for r in range(rows):
        y_top = y1 + r * rh
        for c in range(cols):
            x_left = x1 + c * cw
            text = (
                f"{prefix} Col{c + 1}"
                if r == 0
                else (f"Row{r} Item" if c == 0 else f"{(r * 100 + c * 25)}.50")
            )
            draw.text((x_left + 10, y_top + max(6, rh // 4)), text, fill=(0, 0, 0), font=font)


def _rotate_upright_point_to_cw(
    x: float,
    y: float,
    uw: int,
    uh: int,
    rotate_cw_degrees: Literal[0, 90, 180, 270],
) -> tuple[float, float]:
    if rotate_cw_degrees == 0:
        return (x, y)
    if rotate_cw_degrees == 90:
        return (float(uh) - y, x)
    if rotate_cw_degrees == 180:
        return (float(uw) - x, float(uh) - y)
    return (y, float(uw) - x)


def _apply_degradations(
    img: Image.Image,
    *,
    low_contrast_range: tuple[int, int] | None,
    shadow_strength: float,
) -> Image.Image:
    arr: Any = np.asarray(img, dtype=np.float32)
    if low_contrast_range is not None:
        lo, hi = low_contrast_range
        arr = lo + (arr / 255.0) * float(hi - lo)
    if shadow_strength > 0.0:
        h, w, _ = arr.shape
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        grad = np.float32(1.0) - np.float32(shadow_strength) * (
            np.float32(0.65) * xs + np.float32(0.35) * ys
        )
        arr = arr * grad[:, :, None]
    clipped = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def create_synthetic_table_page(
    path: Path,
    *,
    width: int = 1200,
    height: int = 1000,
    table_rect: tuple[int, int, int, int] = (120, 220, 1080, 740),
    rows: int = 6,
    cols: int = 4,
    style: Literal["grid", "three_line", "borderless"] = "grid",
    header_text: str | None = None,
    body_lines: Sequence[str] = (),
    footer_text: str | None = None,
    second_table_rect: tuple[int, int, int, int] | None = None,
    second_table_rows: int = 4,
    second_table_cols: int = 3,
    second_table_style: Literal["grid", "three_line", "borderless"] = "grid",
    rotate_cw_degrees: Literal[0, 90, 180, 270] = 0,
    skew_degrees: float = 0.0,
    low_contrast_range: tuple[int, int] | None = None,
    shadow_strength: float = 0.0,
    font_size: int = 18,
    image_format: str = "PNG",
) -> SyntheticTablePageResult:
    """Create a realistic synthetic table page image with optional noise, skew, or rotation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=font_size)

    if header_text:
        draw.text((80, 28), header_text, fill=(0, 0, 0), font=font)
        draw.line([(80, 62), (width - 80, 62)], fill=(0, 0, 0), width=1)

    body_y = 82
    for line in body_lines:
        draw.text((80, body_y), line, fill=(0, 0, 0), font=font)
        body_y += font_size + 10

    upright_rects: list[tuple[int, int, int, int]] = [table_rect]
    _draw_synthetic_table(
        draw,
        table_rect,
        rows=rows,
        cols=cols,
        style=style,
        font=font,
        prefix="T1",
    )

    if second_table_rect is not None:
        upright_rects.append(second_table_rect)
        _draw_synthetic_table(
            draw,
            second_table_rect,
            rows=second_table_rows,
            cols=second_table_cols,
            style=second_table_style,
            font=font,
            prefix="T2",
        )

    if footer_text:
        draw.line([(80, height - 64), (width - 80, height - 64)], fill=(0, 0, 0), width=1)
        draw.text((80, height - 48), footer_text, fill=(0, 0, 0), font=font)

    if low_contrast_range is not None or shadow_strength > 0.0:
        img = _apply_degradations(
            img,
            low_contrast_range=low_contrast_range,
            shadow_strength=shadow_strength,
        )

    # Apply skew (CCW) before 90-degree CW rotation so original coords remain traceable.
    skewed_rects: list[tuple[float, float, float, float]] = []
    if abs(skew_degrees) > 1e-6:
        w_pre, h_pre = img.size
        img = img.rotate(
            skew_degrees,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=(255, 255, 255),
        )
        w_post, h_post = img.size
        rad = math.radians(skew_degrees)
        c, s = math.cos(rad), math.sin(rad)
        for rx1, ry1, rx2, ry2 in upright_rects:
            pts = []
            for px, py in ((rx1, ry1), (rx2, ry1), (rx2, ry2), (rx1, ry2)):
                dx, dy = px - w_pre / 2.0, py - h_pre / 2.0
                pts.append((w_post / 2.0 + dx * c + dy * s, h_post / 2.0 - dx * s + dy * c))
            skewed_rects.append(
                (
                    min(p[0] for p in pts),
                    min(p[1] for p in pts),
                    max(p[0] for p in pts),
                    max(p[1] for p in pts),
                )
            )
    else:
        skewed_rects = [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in upright_rects]

    pre_rot_w, pre_rot_h = img.size
    if rotate_cw_degrees == 90:
        img = img.transpose(Image.Transpose.ROTATE_270)
    elif rotate_cw_degrees == 180:
        img = img.transpose(Image.Transpose.ROTATE_180)
    elif rotate_cw_degrees == 270:
        img = img.transpose(Image.Transpose.ROTATE_90)

    final_rects: list[tuple[float, float, float, float]] = []
    for s_rx1, s_ry1, s_rx2, s_ry2 in skewed_rects:
        pts = [
            _rotate_upright_point_to_cw(px, py, pre_rot_w, pre_rot_h, rotate_cw_degrees)
            for px, py in ((s_rx1, s_ry1), (s_rx2, s_ry1), (s_rx2, s_ry2), (s_rx1, s_ry2))
        ]
        final_rects.append(
            (
                min(p[0] for p in pts),
                min(p[1] for p in pts),
                max(p[0] for p in pts),
                max(p[1] for p in pts),
            )
        )

    img.save(path, format=image_format)
    final_w, final_h = img.size
    return SyntheticTablePageResult(
        path=path,
        width=final_w,
        height=final_h,
        upright_width=width,
        upright_height=height,
        upright_table_rects=tuple(upright_rects),
        original_table_rects=tuple(final_rects),
    )


def synthetic_grid(rows: list[list[str]], *, header_rows: int = 1) -> TableGrid:
    return TableGrid(
        table_id="t1",
        row_count=len(rows),
        col_count=len(rows[0]),
        header_row_count=header_rows,
        cells=[
            TableCell(row=r, col=c, text=text, bbox=[40 * c, 20 * r, 40 * c + 40, 20 * r + 20])
            for r, row in enumerate(rows)
            for c, text in enumerate(row)
        ],
    )
