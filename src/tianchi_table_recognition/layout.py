"""Layer 2 TableRegion layout analysis, cropping, and page-coordinate mapping."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from tianchi_table_recognition.gateway import EncodedImage
from tianchi_table_recognition.image_quality import compute_ink_mask, encode_pil_image
from tianchi_table_recognition.models import PageCoordinateTransform, TableRegion


class LayoutAnalysisConfig(BaseModel):
    """Parameters controlling Layer 2 TableRegion detection and cropping."""

    model_config = ConfigDict(frozen=True)

    margin_px: int = Field(default=12, ge=0, le=128)
    min_region_width_ratio: float = Field(default=0.15, gt=0.0, le=1.0)
    min_region_height_ratio: float = Field(default=0.05, gt=0.0, le=1.0)
    min_region_width_px: int = Field(default=48, ge=1)
    min_region_height_px: int = Field(default=32, ge=1)
    min_line_width_ratio: float = Field(default=0.22, gt=0.0, le=1.0)
    min_line_height_ratio: float = Field(default=0.06, gt=0.0, le=1.0)


@dataclass(frozen=True)
class DetectedTableRegion:
    """Cropped TableRegion image paired with its page/original coordinates and payload."""

    region: TableRegion
    cropped_image: Image.Image
    encoded: EncodedImage


@dataclass(frozen=True, slots=True)
class _SegmentRect:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True, slots=True)
class _CandidateRegion:
    x1: int
    y1: int
    x2: int
    y2: int
    method: str
    confidence: float

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


def _close_1d_horizontal(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    if mask.shape[1] < 3:
        return mask
    padded = np.pad(mask, ((0, 0), (1, 1)), mode="constant", constant_values=False)
    dil = padded[:, :-2] | padded[:, 1:-1] | padded[:, 2:]
    dil_pad = np.pad(dil, ((0, 0), (1, 1)), mode="constant", constant_values=True)
    closed: NDArray[np.bool_] = dil_pad[:, :-2] & dil_pad[:, 1:-1] & dil_pad[:, 2:]
    return closed


def _extract_1d_runs(vec: NDArray[np.bool_], min_len: int) -> list[tuple[int, int]]:
    if vec.size < min_len:
        return []
    padded = np.concatenate(([False], vec, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [
        (int(s), int(e)) for s, e in zip(starts, ends, strict=True) if int(e - s) >= min_len
    ]


def _span_overlap_ratio(a1: int, a2: int, b1: int, b2: int) -> float:
    inter = max(0, min(a2, b2) - max(a1, b1))
    denom = max(1, min(a2 - a1, b2 - b1))
    return inter / float(denom)


def _extract_horizontal_lines(
    ink: NDArray[np.bool_],
    min_len: int,
) -> list[_SegmentRect]:
    closed = _close_1d_horizontal(ink)
    raw_runs: list[tuple[int, int, int]] = []
    for y in range(closed.shape[0]):
        if int(closed[y].sum()) < min_len:
            continue
        for x1, x2 in _extract_1d_runs(closed[y], min_len):
            raw_runs.append((y, x1, x2))

    merged: list[_SegmentRect] = []
    for y, x1, x2 in raw_runs:
        matched_idx = -1
        for idx, seg in enumerate(merged):
            if y - seg.y2 <= 4 and _span_overlap_ratio(x1, x2, seg.x1, seg.x2) >= 0.5:
                merged[idx] = _SegmentRect(
                    x1=min(seg.x1, x1),
                    y1=seg.y1,
                    x2=max(seg.x2, x2),
                    y2=max(seg.y2, y + 1),
                )
                matched_idx = idx
                break
        if matched_idx < 0:
            merged.append(_SegmentRect(x1=x1, y1=y, x2=x2, y2=y + 1))
    return merged


def _extract_vertical_lines(
    ink: NDArray[np.bool_],
    min_len: int,
) -> list[_SegmentRect]:
    # Transpose to reuse horizontal 1D line extraction identically.
    return [
        _SegmentRect(x1=seg.y1, y1=seg.x1, x2=seg.y2, y2=seg.x2)
        for seg in _extract_horizontal_lines(ink.T, min_len)
    ]


def _lines_intersect(hline: _SegmentRect, vline: _SegmentRect, tol: int = 6) -> bool:
    return (
        hline.x1 - tol <= vline.x2
        and vline.x1 <= hline.x2 + tol
        and vline.y1 - tol <= hline.y2
        and hline.y1 <= vline.y2 + tol
    )


def _detect_grid_line_regions(
    h_lines: list[_SegmentRect],
    v_lines: list[_SegmentRect],
) -> tuple[list[_CandidateRegion], set[int]]:
    if len(h_lines) < 2 or len(v_lines) < 2:
        return ([], set())

    n_h = len(h_lines)
    n_v = len(v_lines)
    adj: list[list[int]] = [[] for _ in range(n_h + n_v)]
    for hi, hline in enumerate(h_lines):
        for vi, vline in enumerate(v_lines):
            if _lines_intersect(hline, vline):
                adj[hi].append(n_h + vi)
                adj[n_h + vi].append(hi)

    visited = [False] * (n_h + n_v)
    regions: list[_CandidateRegion] = []
    used_h_indices: set[int] = set()

    for start in range(n_h):
        if visited[start] or not adj[start]:
            continue
        queue: deque[int] = deque([start])
        visited[start] = True
        comp_h: list[int] = []
        comp_v: list[int] = []
        while queue:
            node = queue.popleft()
            if node < n_h:
                comp_h.append(node)
            else:
                comp_v.append(node - n_h)
            for nxt in adj[node]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)

        if len(comp_h) >= 2 and len(comp_v) >= 2:
            all_lines = [h_lines[i] for i in comp_h] + [v_lines[i] for i in comp_v]
            regions.append(
                _CandidateRegion(
                    x1=min(seg.x1 for seg in all_lines),
                    y1=min(seg.y1 for seg in all_lines),
                    x2=max(seg.x2 for seg in all_lines),
                    y2=max(seg.y2 for seg in all_lines),
                    method="grid_lines",
                    confidence=0.95,
                )
            )
            used_h_indices.update(comp_h)

    return (regions, used_h_indices)


def _x_iou(a: _SegmentRect, b: _SegmentRect) -> float:
    inter = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    union = max(a.x2, b.x2) - min(a.x1, b.x1)
    return inter / float(max(1, union))


def _rules_align_horizontally(a: _SegmentRect, b: _SegmentRect, page_w: int) -> bool:
    edge_tol = max(24, int(round(page_w * 0.04)))
    if abs(a.x1 - b.x1) <= edge_tol and abs(a.x2 - b.x2) <= edge_tol:
        return True
    return _x_iou(a, b) >= 0.85


def _detect_horizontal_rule_regions(
    ink: NDArray[np.bool_],
    h_lines: list[_SegmentRect],
    used_h_indices: set[int],
    existing_regions: list[_CandidateRegion],
) -> list[_CandidateRegion]:
    page_h, page_w = ink.shape
    remaining: list[_SegmentRect] = []
    for idx, hline in enumerate(h_lines):
        if idx in used_h_indices:
            continue
        cy = (hline.y1 + hline.y2) * 0.5
        cx = (hline.x1 + hline.x2) * 0.5
        inside_existing = any(
            reg.x1 - 8 <= cx <= reg.x2 + 8 and reg.y1 - 8 <= cy <= reg.y2 + 8
            for reg in existing_regions
        )
        if not inside_existing:
            remaining.append(hline)

    if len(remaining) < 2:
        return []

    remaining.sort(key=lambda seg: seg.y1)
    max_gap = max(120, int(round(page_h * 0.45)))
    clusters: list[list[_SegmentRect]] = []
    for line in remaining:
        placed = False
        for cluster in reversed(clusters):
            prev = cluster[-1]
            if line.y1 - prev.y2 <= max_gap and _rules_align_horizontally(prev, line, page_w):
                cluster.append(line)
                placed = True
                break
        if not placed:
            clusters.append([line])

    margin_gap_limit = max(48, int(round(page_h * 0.06)))
    regions: list[_CandidateRegion] = []
    for cluster in clusters:
        # Trim isolated decorative page header/footer divider rules near page edges.
        while len(cluster) >= 3 and (
            cluster[0].y2 < int(page_h * 0.08)
            and (cluster[1].y1 - cluster[0].y2) > margin_gap_limit
        ):
            cluster = cluster[1:]
        while len(cluster) >= 3 and (
            cluster[-1].y1 > int(page_h * 0.92)
            and (cluster[-1].y1 - cluster[-2].y2) > margin_gap_limit
        ):
            cluster = cluster[:-1]
        if len(cluster) < 2:
            continue

        x1 = min(seg.x1 for seg in cluster)
        y1 = min(seg.y1 for seg in cluster)
        x2 = max(seg.x2 for seg in cluster)
        y2 = max(seg.y2 for seg in cluster)
        interior = ink[y1:y2, x1:x2]
        if interior.size == 0 or float(interior.mean()) < 0.002:
            continue
        regions.append(
            _CandidateRegion(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                method="horizontal_rules",
                confidence=0.85,
            )
        )
    return regions


def _detect_borderless_table_regions(
    ink: NDArray[np.bool_],
    cfg: LayoutAnalysisConfig,
) -> list[_CandidateRegion]:
    page_h, page_w = ink.shape
    row_has_ink = ink.sum(axis=1) >= max(3, int(round(page_w * 0.004)))
    if not bool(np.any(row_has_ink)):
        return []

    raw_bands = _extract_1d_runs(row_has_ink, min_len=4)
    merge_gap = max(18, int(round(page_h * 0.025)))
    bands: list[list[int]] = []
    for by1, by2 in raw_bands:
        if bands and by1 - bands[-1][1] <= merge_gap:
            bands[-1][1] = by2
        else:
            bands.append([by1, by2])

    min_h = max(cfg.min_region_height_px, int(round(page_h * cfg.min_region_height_ratio)))
    min_w = max(cfg.min_region_width_px, int(round(page_w * cfg.min_region_width_ratio)))
    min_gutter_w = max(14, int(round(page_w * 0.015)))

    regions: list[_CandidateRegion] = []
    for by1, by2 in bands:
        if by2 - by1 < min_h:
            continue
        if by2 < int(page_h * 0.09) or by1 > int(page_h * 0.91):
            continue
        band_ink = ink[by1:by2, :]
        col_frac = band_ink.mean(axis=0)
        col_runs = _extract_1d_runs(col_frac > 0.008, min_len=6)
        if len(col_runs) < 2:
            continue
        gutters = [
            col_runs[i + 1][0] - col_runs[i][1]
            for i in range(len(col_runs) - 1)
            if (col_runs[i + 1][0] - col_runs[i][1]) >= min_gutter_w
        ]
        if not gutters:
            continue
        bx1 = col_runs[0][0]
        bx2 = col_runs[-1][1]
        if bx2 - bx1 < min_w:
            continue
        regions.append(
            _CandidateRegion(
                x1=bx1,
                y1=by1,
                x2=bx2,
                y2=by2,
                method="text_block_density",
                confidence=0.7,
            )
        )
    return regions


def _filter_and_pad_regions(
    candidates: list[_CandidateRegion],
    *,
    page_w: int,
    page_h: int,
    cfg: LayoutAnalysisConfig,
) -> list[_CandidateRegion]:
    min_w = max(cfg.min_region_width_px, int(round(page_w * cfg.min_region_width_ratio)))
    min_h = max(cfg.min_region_height_px, int(round(page_h * cfg.min_region_height_ratio)))
    sized = [reg for reg in candidates if reg.width >= min_w and reg.height >= min_h]

    # Drop smaller candidates largely nested inside a bigger candidate.
    kept: list[_CandidateRegion] = []
    for reg in sorted(sized, key=lambda r: r.area, reverse=True):
        nested = False
        for parent in kept:
            ix1 = max(reg.x1, parent.x1)
            iy1 = max(reg.y1, parent.y1)
            ix2 = min(reg.x2, parent.x2)
            iy2 = min(reg.y2, parent.y2)
            if ix2 > ix1 and iy2 > iy1:
                inter_area = (ix2 - ix1) * (iy2 - iy1)
                if inter_area >= 0.85 * max(1, reg.area):
                    nested = True
                    break
        if not nested:
            kept.append(reg)

    padded = [
        _CandidateRegion(
            x1=max(0, reg.x1 - cfg.margin_px),
            y1=max(0, reg.y1 - cfg.margin_px),
            x2=min(page_w, reg.x2 + cfg.margin_px),
            y2=min(page_h, reg.y2 + cfg.margin_px),
            method=reg.method,
            confidence=reg.confidence,
        )
        for reg in kept
    ]
    padded.sort(key=lambda r: (r.y1, r.x1))
    return padded


def detect_table_regions(
    processed_image: Image.Image,
    *,
    transform: PageCoordinateTransform | None = None,
    config: LayoutAnalysisConfig | None = None,
) -> tuple[DetectedTableRegion, ...]:
    """Detect and crop TableRegions on a processed page, keeping original coords mapped."""
    cfg = config or LayoutAnalysisConfig()
    rgb = (
        processed_image.convert("RGB")
        if processed_image.mode != "RGB"
        else processed_image
    )
    page_w, page_h = rgb.size
    active_transform = transform or PageCoordinateTransform.identity(page_w, page_h)

    ink = compute_ink_mask(rgb)
    min_h_len = max(40, int(round(page_w * cfg.min_line_width_ratio)))
    min_v_len = max(24, int(round(page_h * cfg.min_line_height_ratio)))
    h_lines = _extract_horizontal_lines(ink, min_len=min_h_len)
    v_lines = _extract_vertical_lines(ink, min_len=min_v_len)

    grid_regions, used_h = _detect_grid_line_regions(h_lines, v_lines)
    rule_regions = _detect_horizontal_rule_regions(ink, h_lines, used_h, grid_regions)
    candidates = grid_regions + rule_regions
    if not candidates:
        candidates = _detect_borderless_table_regions(ink, cfg)

    final_regions = _filter_and_pad_regions(
        candidates, page_w=page_w, page_h=page_h, cfg=cfg
    )
    if not final_regions:
        final_regions = [
            _CandidateRegion(
                x1=0,
                y1=0,
                x2=page_w,
                y2=page_h,
                method="full_page_fallback",
                confidence=0.5,
            )
        ]

    results: list[DetectedTableRegion] = []
    for idx, reg in enumerate(final_regions):
        cropped = rgb.crop((reg.x1, reg.y1, reg.x2, reg.y2))
        crop_w, crop_h = cropped.size
        bbox_proc = (float(reg.x1), float(reg.y1), float(reg.x2), float(reg.y2))
        orig_bbox = active_transform.map_processed_bbox_to_original(bbox_proc)
        region = TableRegion(
            region_id=f"region_{idx}",
            bbox=bbox_proc,
            original_page_bbox=orig_bbox,
            crop_width=crop_w,
            crop_height=crop_h,
            confidence=reg.confidence,
            detection_method=reg.method,
        )
        results.append(
            DetectedTableRegion(
                region=region,
                cropped_image=cropped,
                encoded=encode_pil_image(cropped),
            )
        )
    return tuple(results)
