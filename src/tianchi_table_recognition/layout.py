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


@dataclass(frozen=True)
class _CandidateBox:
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
) -> list[tuple[int, int, int, int]]:
    closed = _close_1d_horizontal(ink)
    raw_runs: list[tuple[int, int, int]] = []
    for y in range(closed.shape[0]):
        if int(closed[y].sum()) < min_len:
            continue
        for x1, x2 in _extract_1d_runs(closed[y], min_len):
            raw_runs.append((y, x1, x2))

    merged: list[list[int]] = []
    for y, x1, x2 in raw_runs:
        matched = False
        for box in merged:
            if y - box[3] <= 4 and _span_overlap_ratio(x1, x2, box[0], box[2]) >= 0.5:
                box[0] = min(box[0], x1)
                box[2] = max(box[2], x2)
                box[3] = max(box[3], y + 1)
                matched = True
                break
        if not matched:
            merged.append([x1, y, x2, y + 1])
    return [(b[0], b[1], b[2], b[3]) for b in merged]


def _extract_vertical_lines(
    ink: NDArray[np.bool_],
    min_len: int,
) -> list[tuple[int, int, int, int]]:
    # Transpose to reuse horizontal 1D line extraction identically.
    t_lines = _extract_horizontal_lines(ink.T, min_len)
    return [(y1, x1, y2, x2) for x1, y1, x2, y2 in t_lines]


def _lines_intersect(
    hline: tuple[int, int, int, int],
    vline: tuple[int, int, int, int],
    tol: int = 6,
) -> bool:
    hx1, hy1, hx2, hy2 = hline
    vx1, vy1, vx2, vy2 = vline
    return (
        hx1 - tol <= vx2
        and vx1 <= hx2 + tol
        and vy1 - tol <= hy2
        and hy1 <= vy2 + tol
    )


def _detect_grid_line_boxes(
    h_lines: list[tuple[int, int, int, int]],
    v_lines: list[tuple[int, int, int, int]],
) -> tuple[list[_CandidateBox], set[int]]:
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
    boxes: list[_CandidateBox] = []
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
            boxes.append(
                _CandidateBox(
                    x1=min(b[0] for b in all_lines),
                    y1=min(b[1] for b in all_lines),
                    x2=max(b[2] for b in all_lines),
                    y2=max(b[3] for b in all_lines),
                    method="grid_lines",
                    confidence=0.95,
                )
            )
            used_h_indices.update(comp_h)

    return (boxes, used_h_indices)


def _x_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    union = max(a[2], b[2]) - min(a[0], b[0])
    return inter / float(max(1, union))


def _rules_align_horizontally(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    page_w: int,
) -> bool:
    edge_tol = max(24, int(round(page_w * 0.04)))
    if abs(a[0] - b[0]) <= edge_tol and abs(a[2] - b[2]) <= edge_tol:
        return True
    return _x_iou(a, b) >= 0.85


def _detect_horizontal_rule_boxes(
    ink: NDArray[np.bool_],
    h_lines: list[tuple[int, int, int, int]],
    used_h_indices: set[int],
    existing_boxes: list[_CandidateBox],
) -> list[_CandidateBox]:
    page_h, page_w = ink.shape
    remaining: list[tuple[int, int, int, int]] = []
    for idx, hline in enumerate(h_lines):
        if idx in used_h_indices:
            continue
        cy = (hline[1] + hline[3]) * 0.5
        cx = (hline[0] + hline[2]) * 0.5
        inside_existing = any(
            box.x1 - 8 <= cx <= box.x2 + 8 and box.y1 - 8 <= cy <= box.y2 + 8
            for box in existing_boxes
        )
        if not inside_existing:
            remaining.append(hline)

    if len(remaining) < 2:
        return []

    remaining.sort(key=lambda b: b[1])
    max_gap = max(120, int(round(page_h * 0.45)))
    clusters: list[list[tuple[int, int, int, int]]] = []
    for line in remaining:
        placed = False
        for cluster in reversed(clusters):
            prev = cluster[-1]
            if line[1] - prev[3] <= max_gap and _rules_align_horizontally(prev, line, page_w):
                cluster.append(line)
                placed = True
                break
        if not placed:
            clusters.append([line])

    margin_gap_limit = max(90, int(round(page_h * 0.10)))
    boxes: list[_CandidateBox] = []
    for cluster in clusters:
        # Trim isolated decorative page header/footer rule separated by a large gap
        while len(cluster) >= 3 and (
            cluster[0][3] < int(page_h * 0.08)
            and (cluster[1][1] - cluster[0][3]) > margin_gap_limit
        ):
            cluster = cluster[1:]
        while len(cluster) >= 3 and (
            cluster[-1][1] > int(page_h * 0.92)
            and (cluster[-1][1] - cluster[-2][3]) > margin_gap_limit
        ):
            cluster = cluster[:-1]
        if len(cluster) < 2:
            continue

        x1 = min(b[0] for b in cluster)
        y1 = min(b[1] for b in cluster)
        x2 = max(b[2] for b in cluster)
        y2 = max(b[3] for b in cluster)
        interior = ink[y1:y2, x1:x2]
        if interior.size == 0 or float(interior.mean()) < 0.002:
            continue
        boxes.append(
            _CandidateBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                method="horizontal_rules",
                confidence=0.85,
            )
        )
    return boxes


def _detect_borderless_table_boxes(
    ink: NDArray[np.bool_],
    cfg: LayoutAnalysisConfig,
) -> list[_CandidateBox]:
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

    boxes: list[_CandidateBox] = []
    for by1, by2 in bands:
        if by2 - by1 < min_h:
            continue
        if by2 < int(page_h * 0.09) or by1 > int(page_h * 0.91):
            continue
        band_ink = ink[by1:by2, :]
        col_frac = band_ink.mean(axis=0)
        ink_cols = col_frac > 0.008
        col_runs = _extract_1d_runs(ink_cols, min_len=6)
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
        boxes.append(
            _CandidateBox(
                x1=bx1,
                y1=by1,
                x2=bx2,
                y2=by2,
                method="text_block_density",
                confidence=0.7,
            )
        )
    return boxes


def _filter_and_pad_boxes(
    candidates: list[_CandidateBox],
    *,
    page_w: int,
    page_h: int,
    cfg: LayoutAnalysisConfig,
) -> list[_CandidateBox]:
    min_w = max(cfg.min_region_width_px, int(round(page_w * cfg.min_region_width_ratio)))
    min_h = max(cfg.min_region_height_px, int(round(page_h * cfg.min_region_height_ratio)))
    sized = [b for b in candidates if b.width >= min_w and b.height >= min_h]

    # Drop smaller candidates largely nested inside a bigger candidate.
    kept: list[_CandidateBox] = []
    for box in sorted(sized, key=lambda b: b.area, reverse=True):
        nested = False
        for parent in kept:
            ix1 = max(box.x1, parent.x1)
            iy1 = max(box.y1, parent.y1)
            ix2 = min(box.x2, parent.x2)
            iy2 = min(box.y2, parent.y2)
            if ix2 > ix1 and iy2 > iy1:
                inter_area = (ix2 - ix1) * (iy2 - iy1)
                if inter_area >= 0.85 * max(1, box.area):
                    nested = True
                    break
        if not nested:
            kept.append(box)

    padded = [
        _CandidateBox(
            x1=max(0, box.x1 - cfg.margin_px),
            y1=max(0, box.y1 - cfg.margin_px),
            x2=min(page_w, box.x2 + cfg.margin_px),
            y2=min(page_h, box.y2 + cfg.margin_px),
            method=box.method,
            confidence=box.confidence,
        )
        for box in kept
    ]
    padded.sort(key=lambda b: (b.y1, b.x1))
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

    grid_boxes, used_h = _detect_grid_line_boxes(h_lines, v_lines)
    rule_boxes = _detect_horizontal_rule_boxes(ink, h_lines, used_h, grid_boxes)
    candidates = grid_boxes + rule_boxes
    if not candidates:
        candidates = _detect_borderless_table_boxes(ink, cfg)

    final_boxes = _filter_and_pad_boxes(
        candidates, page_w=page_w, page_h=page_h, cfg=cfg
    )
    if not final_boxes:
        final_boxes = [
            _CandidateBox(
                x1=0,
                y1=0,
                x2=page_w,
                y2=page_h,
                method="full_page_fallback",
                confidence=0.5,
            )
        ]

    results: list[DetectedTableRegion] = []
    for idx, box in enumerate(final_boxes):
        cropped = rgb.crop((box.x1, box.y1, box.x2, box.y2))
        crop_w, crop_h = cropped.size
        bbox_proc = (float(box.x1), float(box.y1), float(box.x2), float(box.y2))
        orig_bbox = active_transform.map_processed_bbox_to_original(bbox_proc)
        region = TableRegion(
            region_id=f"region_{idx}",
            bbox=bbox_proc,
            original_page_bbox=orig_bbox,
            crop_width=crop_w,
            crop_height=crop_h,
            confidence=box.confidence,
            detection_method=box.method,
        )
        results.append(
            DetectedTableRegion(
                region=region,
                cropped_image=cropped,
                encoded=encode_pil_image(cropped),
            )
        )
    return tuple(results)
