"""Align DashScope advanced recognition results with cells in the same image."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Annotated

from pydantic import BaseModel, Field, FiniteFloat

from tianchi_table_recognition.models import TableGrid

type BBox = tuple[float, float, float, float]
PositiveLength = Annotated[FiniteFloat, Field(gt=0)]


class OcrWord(BaseModel):
    text: str
    rotate_rect: tuple[FiniteFloat, FiniteFloat, PositiveLength, PositiveLength, FiniteFloat]

    def bbox(self) -> BBox:
        cx, cy, width, height, degrees = self.rotate_rect
        angle = math.radians(degrees)
        cosine, sine = abs(math.cos(angle)), abs(math.sin(angle))
        dx = (width * cosine + height * sine) / 2
        dy = (width * sine + height * cosine) / 2
        return cx - dx, cy - dy, cx + dx, cy + dy


class OcrResult(BaseModel):
    """The ocr_result object in DashScope's advanced_recognition response."""

    words_info: list[OcrWord]


@dataclass(frozen=True)
class _TextBlock:
    text: str
    bbox: BBox


def _line_text(blocks: list[_TextBlock]) -> str:
    ordered = sorted(blocks, key=lambda b: b.bbox[0])
    parts = [ordered[0].text]
    for previous, current in pairwise(ordered):
        gap = current.bbox[0] - previous.bbox[2]
        height = min(current.bbox[3] - current.bbox[1], previous.bbox[3] - previous.bbox[1])
        if gap > height / 4 and not (previous.text[-1].isspace() or current.text[0].isspace()):
            parts.append(" ")
        parts.append(current.text)
    return "".join(parts)


def _reading_order(blocks: list[_TextBlock]) -> str:
    # Group by vertical overlap before sorting horizontally. Adjacent words on
    # the same printed line frequently have slightly different top coordinates.
    lines: list[list[_TextBlock]] = []
    for block in sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0])):
        if lines:
            anchor = lines[-1][0].bbox
            top, bottom = block.bbox[1], block.bbox[3]
            overlap = min(bottom, anchor[3]) - max(top, anchor[1])
            if overlap >= 0.5 * min(bottom - top, anchor[3] - anchor[1]):
                lines[-1].append(block)
                continue
        lines.append([block])
    return "\n".join(_line_text(line) for line in lines)


def align_ocr_text(tables: Sequence[TableGrid], ocr: OcrResult) -> list[TableGrid]:
    """Assign pixel-space OCR lines to cells, retaining ambiguity for local rereads."""
    boxes = {
        (t, c): cell.bbox
        for t, table in enumerate(tables)
        for c, cell in enumerate(table.cells)
        if cell.bbox is not None and len(cell.bbox) == 4
    }
    by_cell: defaultdict[tuple[int, int], list[_TextBlock]] = defaultdict(list)
    ambiguous_cells: set[tuple[int, int]] = set()
    for word in ocr.words_info:
        if not word.text.strip():
            continue
        box = word.bbox()
        left, top, right, bottom = box
        area = (right - left) * (bottom - top)
        candidates = {}
        for index, (x1, y1, x2, y2) in boxes.items():
            overlap = max(0.0, min(right, x2) - max(left, x1)) * max(
                0.0, min(bottom, y2) - max(top, y1)
            )
            # Tolerate minor boundary jitter. When a line substantially covers
            # two cells, the line-level API cannot locate their individual words.
            # A narrow value column can occupy only a few percent of a long line.
            comparable_area = min(right - left, x2 - x1) * min(bottom - top, y2 - y1)
            if comparable_area > 0 and overlap >= 0.2 * comparable_area:
                candidates[index] = overlap
        if len(candidates) > 1:
            ambiguous_cells.update(candidates)
        elif candidates:
            owner, overlap = next(iter(candidates.items()))
            if overlap > area / 2:
                by_cell[owner].append(_TextBlock(word.text, box))
            else:
                ambiguous_cells.add(owner)

    result = []
    for t, table in enumerate(tables):
        cells = []
        for c, cell in enumerate(table.cells):
            text = _reading_order(by_cell[t, c]) or None
            uncertain = cell.uncertain or text is None or (t, c) in ambiguous_cells
            cells.append(cell.model_copy(update={"text": text, "uncertain": uncertain}))
        result.append(table.model_copy(update={"cells": cells}))
    return result
