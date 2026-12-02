"""Layer 1 quality-aware image preprocessing router with exact reversible geometry."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter
from pydantic import BaseModel, ConfigDict, Field

from tianchi_table_recognition.gateway import EncodedImage
from tianchi_table_recognition.models import (
    ImageQualityMetrics,
    PageCoordinateTransform,
    PagePreprocessingMetadata,
)


class ImageEnhancementConfig(BaseModel):
    """Thresholds and parameters governing Layer 1 quality-aware preprocessing."""

    model_config = ConfigDict(frozen=True)

    low_res_min_edge: int = Field(default=900, ge=64)
    low_res_max_edge: int = Field(default=1400, ge=64)
    upscale_factor: int = Field(default=2, ge=1, le=4)
    max_upscaled_edge: int = Field(default=4096, ge=512)
    low_contrast_threshold: float = Field(default=120.0, ge=1.0)
    dark_background_threshold: float = Field(default=210.0, ge=1.0, le=255.0)
    shadow_threshold: float = Field(default=35.0, ge=1.0)
    clahe_clip_limit: float = Field(default=2.0, gt=0.0)
    clahe_tile_grid_size: int = Field(default=8, ge=2, le=32)
    deskew_min_angle_degrees: float = Field(default=0.6, ge=0.1)
    deskew_max_angle_degrees: float = Field(default=12.0, ge=1.0, le=30.0)
    deskew_min_improvement_ratio: float = Field(default=1.08, ge=1.0)
    rotation_aspect_ratio_threshold: float = Field(default=1.35, gt=1.0)


@dataclass(frozen=True)
class ProcessedPageImage:
    """In-memory preprocessed page image with metadata and coordinate transform."""

    image: Image.Image
    metadata: PagePreprocessingMetadata
    transform: PageCoordinateTransform


def encode_pil_image(image: Image.Image) -> EncodedImage:
    """Encode an in-memory PIL image as a filename-free lossless PNG EncodedImage."""
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    width, height = rgb.size
    return EncodedImage(
        mime_type="image/png",
        data_base64=base64.b64encode(buf.getvalue()).decode("ascii"),
        width=width,
        height=height,
    )


def _downsample_max_edge(image: Image.Image, max_edge: int) -> Image.Image:
    w, h = image.size
    scale = min(1.0, float(max_edge) / max(w, h))
    if scale >= 1.0:
        return image
    return image.resize(
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        Image.Resampling.BILINEAR,
    )


def _estimate_background_image(image: Image.Image) -> Image.Image:
    """Estimate smooth local background illumination on an L or RGB image."""
    w, h = image.size
    small = _downsample_max_edge(image, 96)
    if small.size[0] < 8 or small.size[1] < 8:
        small = image.resize(
            (max(8, small.size[0]), max(8, small.size[1])),
            Image.Resampling.BILINEAR,
        )
    bg_small = small.filter(ImageFilter.MaxFilter(size=5)).filter(
        ImageFilter.GaussianBlur(radius=3)
    )
    return bg_small.resize((w, h), Image.Resampling.BILINEAR)


def _normalize_against_background(image: Image.Image) -> NDArray[np.float32]:
    bg_full = _estimate_background_image(image)
    img_arr = np.asarray(image, dtype=np.float32)
    bg_arr = np.asarray(bg_full, dtype=np.float32)
    norm: NDArray[np.float32] = np.clip((img_arr / np.maximum(bg_arr, 1.0)) * 255.0, 0.0, 255.0)
    return norm


def compute_ink_mask(image: Image.Image) -> NDArray[np.bool_]:
    """Compute a shadow-robust boolean foreground ink mask (True = foreground ink)."""
    gray_img = image.convert("L")
    norm_arr = _normalize_against_background(gray_img)
    bg_val = float(np.percentile(norm_arr, 90))
    fg_val = float(np.percentile(norm_arr, 1))
    contrast = bg_val - fg_val
    if contrast < 12.0:
        return np.zeros(norm_arr.shape, dtype=np.bool_)
    threshold = fg_val + 0.55 * contrast
    mask: NDArray[np.bool_] = norm_arr < threshold
    return mask


def assess_image_quality(
    image: Image.Image,
    config: ImageEnhancementConfig | None = None,
) -> ImageQualityMetrics:
    """Measure resolution, foreground-background contrast, and shadow illumination range."""
    cfg = config or ImageEnhancementConfig()
    width, height = image.size
    gray = np.asarray(image.convert("L"), dtype=np.float32)

    bg_lum = float(np.percentile(gray, 90))
    fg_lum = float(np.percentile(gray, 1))
    contrast = max(0.0, bg_lum - fg_lum)

    grid_rows = 4
    grid_cols = 4
    row_edges = np.linspace(0, height, grid_rows + 1, dtype=int)
    col_edges = np.linspace(0, width, grid_cols + 1, dtype=int)
    tile_bgs: list[float] = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            patch = gray[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            if patch.size > 0:
                tile_bgs.append(float(np.percentile(patch, 90)))
    shadow_range = max(tile_bgs) - min(tile_bgs) if tile_bgs else 0.0

    min_edge = min(width, height)
    max_edge = max(width, height)
    is_low_resolution = min_edge < cfg.low_res_min_edge and max_edge < cfg.low_res_max_edge
    is_low_contrast = (
        contrast < cfg.low_contrast_threshold or bg_lum < cfg.dark_background_threshold
    )
    has_shadow = shadow_range >= cfg.shadow_threshold

    return ImageQualityMetrics(
        width=width,
        height=height,
        min_edge=min_edge,
        max_edge=max_edge,
        background_luminance=round(bg_lum, 2),
        foreground_luminance=round(fg_lum, 2),
        fg_bg_contrast=round(contrast, 2),
        shadow_range=round(shadow_range, 2),
        is_low_resolution=is_low_resolution,
        is_low_contrast=is_low_contrast,
        has_shadow=has_shadow,
    )


def _dilate_3x3(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    dilated: NDArray[np.bool_] = (
        padded[:-2, :-2]
        | padded[:-2, 1:-1]
        | padded[:-2, 2:]
        | padded[1:-1, :-2]
        | padded[1:-1, 1:-1]
        | padded[1:-1, 2:]
        | padded[2:, :-2]
        | padded[2:, 1:-1]
        | padded[2:, 2:]
    )
    return dilated


def detect_quarter_turn_rotation(
    image: Image.Image,
    config: ImageEnhancementConfig | None = None,
) -> Literal[0, 90, 180, 270]:
    """Detect whether a page is rotated 90°/270° and return the CW fix angle."""
    cfg = config or ImageEnhancementConfig()
    sample = _downsample_max_edge(image, 800)

    ink = compute_ink_mask(sample)
    sh, sw = ink.shape
    text = ink.copy()
    text[ink.mean(axis=1) > 0.25, :] = False
    text[:, ink.mean(axis=0) > 0.25] = False
    if int(text.sum()) < 50:
        return 0

    dilated = _dilate_3x3(text)
    min_dim = min(sw, sh)
    lags = sorted(
        {
            max(4, int(min_dim * frac))
            for frac in (0.012, 0.018, 0.025, 0.035)
            if max(4, int(min_dim * frac)) < max(5, min_dim // 4)
        }
    )
    if not lags:
        return 0

    hx = sum(float(np.mean(dilated[:, :-lag] & dilated[:, lag:])) for lag in lags)
    vy = sum(float(np.mean(dilated[:-lag, :] & dilated[lag:, :])) for lag in lags)
    if vy <= hx * cfg.rotation_aspect_ratio_threshold:
        return 0

    ys, xs = np.where(text)
    y_mid = (float(ys.min()) + float(ys.max())) / 2.0
    vertical_bias = int(np.sum(ys < y_mid)) - int(np.sum(ys >= y_mid))
    # Upright top/header sits on right edge under 90° CW vs left edge under 270° CW.
    right_band = int(np.sum(xs >= sw * 0.78))
    left_band = int(np.sum(xs <= sw * 0.22))
    header_bias = right_band - left_band
    if vertical_bias + header_bias >= 0:
        return 270
    return 90


def _apply_cw_rotation(
    image: Image.Image,
    rotation_cw_degrees: Literal[0, 90, 180, 270],
) -> Image.Image:
    if rotation_cw_degrees == 0:
        return image
    if rotation_cw_degrees == 90:
        return image.transpose(Image.Transpose.ROTATE_270)
    if rotation_cw_degrees == 180:
        return image.transpose(Image.Transpose.ROTATE_180)
    return image.transpose(Image.Transpose.ROTATE_90)


def _projection_sharpness(mask_img: Image.Image, angle: float) -> float:
    rotated = (
        mask_img
        if abs(angle) < 1e-9
        else mask_img.rotate(
            angle,
            resample=Image.Resampling.NEAREST,
            expand=False,
            fillcolor=0,
        )
    )
    arr = np.asarray(rotated, dtype=np.float32)
    h_proj = arr.sum(axis=1)
    v_proj = arr.sum(axis=0)
    return float(np.sum(np.diff(h_proj) ** 2) + np.sum(np.diff(v_proj) ** 2))


def detect_skew_angle(
    image: Image.Image,
    config: ImageEnhancementConfig | None = None,
) -> float:
    """Estimate the CCW correction angle (in degrees) needed to deskew the page."""
    cfg = config or ImageEnhancementConfig()
    sample = _downsample_max_edge(image, 600)

    ink = compute_ink_mask(sample)
    if int(ink.sum()) < 100:
        return 0.0

    mask_img = Image.fromarray((ink.astype(np.uint8) * 255), mode="L")
    zero_score = _projection_sharpness(mask_img, 0.0)
    if zero_score <= 0.0:
        return 0.0

    max_ang = cfg.deskew_max_angle_degrees
    coarse_angles = np.arange(-max_ang, max_ang + 0.01, 1.0)
    best_angle = 0.0
    best_score = zero_score
    for ang in coarse_angles:
        score = _projection_sharpness(mask_img, float(ang))
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    fine_angles = np.arange(
        max(-max_ang, best_angle - 1.0),
        min(max_ang, best_angle + 1.0) + 0.01,
        0.2,
    )
    for ang in fine_angles:
        score = _projection_sharpness(mask_img, float(ang))
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    best_angle = round(best_angle, 2)
    if abs(best_angle) < cfg.deskew_min_angle_degrees:
        return 0.0
    if best_score < zero_score * cfg.deskew_min_improvement_ratio:
        return 0.0
    return best_angle


def remove_shadow(image: Image.Image) -> Image.Image:
    """Normalize uneven illumination shadows while preserving foreground ink."""
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    normalized = _normalize_against_background(rgb).astype(np.uint8)
    return Image.fromarray(normalized, mode="RGB")


def apply_clahe(
    image: Image.Image,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> Image.Image:
    """Apply Contrast Limited Adaptive Histogram Equalization on luminance (YCbCr Y)."""
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    ycbcr = rgb.convert("YCbCr")
    y_ch, cb_ch, cr_ch = ycbcr.split()
    y_arr = np.asarray(y_ch, dtype=np.uint8)
    h, w = y_arr.shape

    # Expand narrow global dynamic range before local tile equalization so
    # clipped-histogram redistribution does not compress sparse foreground ink.
    y_lo = float(np.percentile(y_arr, 0.5))
    y_hi = float(np.percentile(y_arr, 99.5))
    if 1.0 <= (y_hi - y_lo) < 200.0:
        y_stretched = np.clip(
            np.round((y_arr.astype(np.float32) - y_lo) * (255.0 / (y_hi - y_lo))),
            0.0,
            255.0,
        ).astype(np.uint8)
        y_arr = y_stretched

    eff_grid = max(1, min(tile_grid_size, h // 8, w // 8))
    if eff_grid <= 1:
        merged_fallback = Image.merge(
            "YCbCr", (Image.fromarray(y_arr, mode="L"), cb_ch, cr_ch)
        )
        return merged_fallback.convert("RGB")

    row_edges = np.linspace(0, h, eff_grid + 1, dtype=int)
    col_edges = np.linspace(0, w, eff_grid + 1, dtype=int)
    luts = np.zeros((eff_grid, eff_grid, 256), dtype=np.float32)

    for ty in range(eff_grid):
        r0, r1 = int(row_edges[ty]), int(row_edges[ty + 1])
        for tx in range(eff_grid):
            c0, c1 = int(col_edges[tx]), int(col_edges[tx + 1])
            tile = y_arr[r0:r1, c0:c1]
            total = int(tile.size)
            if total <= 0:
                luts[ty, tx] = np.arange(256, dtype=np.float32)
                continue
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.int64)
            clip_val = max(1, int(round(clip_limit * (total / 256.0))))
            excess = int(np.sum(np.maximum(hist - clip_val, 0)))
            clipped = np.minimum(hist, clip_val)
            inc, rem = divmod(excess, 256)
            clipped += inc
            if rem > 0:
                step = max(1, 256 // rem)
                clipped[: rem * step : step] += 1
            cdf = np.cumsum(clipped).astype(np.float32)
            luts[ty, tx] = np.clip((cdf / float(total)) * 255.0, 0.0, 255.0)

    gy = np.clip(
        (np.arange(h, dtype=np.float32) + 0.5) * eff_grid / float(h) - 0.5,
        0.0,
        eff_grid - 1.0,
    )
    gx = np.clip(
        (np.arange(w, dtype=np.float32) + 0.5) * eff_grid / float(w) - 0.5,
        0.0,
        eff_grid - 1.0,
    )

    y0 = np.floor(gy).astype(np.intp)
    x0 = np.floor(gx).astype(np.intp)
    y1 = np.minimum(y0 + 1, eff_grid - 1)
    x1 = np.minimum(x0 + 1, eff_grid - 1)
    wy = (gy - y0)[:, None]
    wx = (gx - x0)[None, :]

    tl: Any = luts[y0[:, None], x0[None, :], y_arr]
    tr: Any = luts[y0[:, None], x1[None, :], y_arr]
    bl: Any = luts[y1[:, None], x0[None, :], y_arr]
    br: Any = luts[y1[:, None], x1[None, :], y_arr]

    top = tl * (1.0 - wx) + tr * wx
    bot = bl * (1.0 - wx) + br * wx
    enhanced_y = np.clip(np.round(top * (1.0 - wy) + bot * wy), 0.0, 255.0).astype(np.uint8)

    merged = Image.merge("YCbCr", (Image.fromarray(enhanced_y, mode="L"), cb_ch, cr_ch))
    return merged.convert("RGB")


def preprocess_page_image(
    image: Image.Image,
    *,
    config: ImageEnhancementConfig | None = None,
) -> ProcessedPageImage:
    """Run Layer 1 quality-aware preprocessing without mutating the input image."""
    cfg = config or ImageEnhancementConfig()
    rgb = image.convert("RGB") if image.mode != "RGB" else image.copy()
    orig_w, orig_h = rgb.size
    operations: list[str] = []

    rotation_cw = detect_quarter_turn_rotation(rgb, cfg)
    if rotation_cw != 0:
        rgb = _apply_cw_rotation(rgb, rotation_cw)
        operations.append(f"rotate_cw_{rotation_cw}")
    rot_w, rot_h = rgb.size

    deskew_angle = detect_skew_angle(rgb, cfg)
    if abs(deskew_angle) > 1e-6:
        rgb = rgb.rotate(
            deskew_angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=(255, 255, 255),
        )
        operations.append(f"deskew_{deskew_angle:+.2f}deg")
    deskew_w, deskew_h = rgb.size

    pre_upscale_quality = assess_image_quality(rgb, cfg)

    scale_factor = 1.0
    min_edge = min(deskew_w, deskew_h)
    max_edge = max(deskew_w, deskew_h)
    if (
        cfg.upscale_factor > 1
        and min_edge < cfg.low_res_min_edge
        and max_edge < cfg.low_res_max_edge
    ):
        target_scale = min(float(cfg.upscale_factor), float(cfg.max_upscaled_edge) / max_edge)
        if target_scale > 1.05:
            new_w = max(1, int(round(deskew_w * target_scale)))
            new_h = max(1, int(round(deskew_h * target_scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
            scale_factor = round(new_w / float(deskew_w), 6)
            operations.append(f"upscale_{scale_factor:g}x")
    proc_w, proc_h = rgb.size

    quality = assess_image_quality(rgb, cfg) if scale_factor != 1.0 else pre_upscale_quality
    shadow_applied = False
    should_apply_clahe = quality.is_low_contrast
    if quality.has_shadow:
        rgb = remove_shadow(rgb)
        shadow_applied = True
        operations.append("shadow_removal")
        should_apply_clahe = assess_image_quality(rgb, cfg).is_low_contrast

    clahe_applied = False
    if should_apply_clahe:
        rgb = apply_clahe(
            rgb,
            clip_limit=cfg.clahe_clip_limit,
            tile_grid_size=cfg.clahe_tile_grid_size,
        )
        clahe_applied = True
        operations.append("clahe")

    transform = PageCoordinateTransform(
        original_width=orig_w,
        original_height=orig_h,
        rotated_width=rot_w,
        rotated_height=rot_h,
        deskewed_width=deskew_w,
        deskewed_height=deskew_h,
        processed_width=proc_w,
        processed_height=proc_h,
        rotation_cw_degrees=rotation_cw,
        deskew_angle_degrees=deskew_angle,
        scale_factor=scale_factor,
    )
    metadata = PagePreprocessingMetadata(
        enhancement_enabled=True,
        rotation_cw_degrees=rotation_cw,
        deskew_angle_degrees=deskew_angle,
        scale_factor=scale_factor,
        shadow_removal_applied=shadow_applied,
        clahe_applied=clahe_applied,
        operations_applied=tuple(operations),
        quality_metrics=pre_upscale_quality,
        coordinate_transform=transform,
    )
    return ProcessedPageImage(image=rgb, metadata=metadata, transform=transform)
