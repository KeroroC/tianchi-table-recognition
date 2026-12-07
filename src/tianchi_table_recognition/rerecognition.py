"""Layer 4 anti-hallucination local re-recognition via bbox-driven 2x/4x original crops."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from itertools import islice
from typing import Any

from PIL import Image

from tianchi_table_recognition.gateway import (
    BudgetExceededError,
    ComplianceError,
    EncodedImage,
    ModelGateway,
)
from tianchi_table_recognition.image_quality import encode_pil_image
from tianchi_table_recognition.locator import LocatedContext, TableLocator
from tianchi_table_recognition.models import (
    AnswerFormat,
    ModelRole,
    PageArtifact,
    Question,
    QuestionResult,
    QuestionType,
    TableCell,
    TableGrid,
    TableSubtotalOutcome,
)
from tianchi_table_recognition.preprocessing import PreparedPage
from tianchi_table_recognition.text_matching import (
    extract_search_tokens,
    normalize_text_for_match,
    strip_json_fences,
    token_overlap_score,
)
from tianchi_table_recognition.validator import AnswerValidator

DEFAULT_CROP_MAX_EDGE = 4096
LOCAL_RERECOGNITION_STAGE = "stage2_local_rerecognition"


class RerecognitionTrigger(StrEnum):
    """Trigger reasons for Layer 4 local visual re-recognition."""

    SUBTOTAL_MISMATCH = "subtotal_mismatch"
    UNCERTAIN_CELL = "uncertain_cell"
    VALIDATION_FAILED = "validation_failed"
    HIGH_RISK_LOW_CONFIDENCE = "high_risk_low_confidence"


class RerecognitionSkipReason(StrEnum):
    """Safe degradation reasons when triggered local re-recognition cannot run."""

    NO_TARGET_CELLS = "no_target_cells"
    MISSING_PRESERVED_PAGE = "missing_preserved_page"
    NO_USABLE_BBOX = "no_usable_bbox"
    VISION_VERIFY_ERROR = "vision_verify_error"

DEFAULT_LOCAL_RERECOGNITION_SYSTEM_PROMPT = (
    "You are an accurate visual cell verification assistant. Inspect ONLY the provided "
    "high-resolution cropped table cell image and read its verbatim text. "
    "Return strict JSON only with keys 'text' and 'uncertain', e.g. "
    '{"text": "1,234.56", "uncertain": false}. '
    'If the cropped text is still blurry or illegible, return {"text": null, "uncertain": true}; '
    "never guess."
)

_HIGH_RISK_AMOUNT_RE = re.compile(
    r"(?:金额|收入|营收|利润|成本|费用|资产|负债|现金|余额|单价|总价|总额|合计|小计|"
    r"元|万元|亿元|美元|人民币|¥|￥|\$|(?:USD|CNY|RMB)(?=\s*[+-]?\d)|"
    r"amount|revenue|profit|cost|price|balance|total)",
    re.IGNORECASE,
)
_HIGH_RISK_DATE_RE = re.compile(
    r"(?:日期|时间|成立时间|签发|到期|截止|出生|年份|季度|date|year|month|day|"
    r"\d{4}[-/.年]\d{1,2}(?:[-/.月]\d{1,2}日?)?)",
    re.IGNORECASE,
)
_HIGH_RISK_PERCENT_RE = re.compile(
    r"(?:百分比|百分数|比例|占比|比率|增长率|同比|环比|毛利率|净利率|利率|税率|率|%|"
    r"percent|ratio|rate)",
    re.IGNORECASE,
)
_HIGH_RISK_ID_RE = re.compile(
    r"(?:编号|编码|代码|证件号|身份证|统一社会信用代码|税号|账号|卡号|订单号|合同号|"
    r"发票号|流水号|序列号|单号|工号|学号|手机号|电话|邮编|"
    r"\bcode\b|\bid\b|\bno\.|\bserial\b|\baccount\b|\binvoice\b)",
    re.IGNORECASE,
)
_NUMERIC_TOKEN_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
_WHITESPACE_RE = re.compile(r"\s+")


def _safe_crop_box(
    bbox: Sequence[float] | None,
    *,
    page_width: int,
    page_height: int,
    margin_px: int,
) -> tuple[int, int, int, int] | None:
    if bbox is None or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None

    left = max(0, math.floor(x1 - margin_px))
    top = max(0, math.floor(y1 - margin_px))
    right = min(page_width, math.ceil(x2 + margin_px))
    bottom = min(page_height, math.ceil(y2 + margin_px))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def crop_cell_image(
    page: PreparedPage,
    bbox: Sequence[float] | None,
    *,
    scale: int,
    margin_px: int,
    max_edge: int = DEFAULT_CROP_MAX_EDGE,
) -> EncodedImage | None:
    """Crop a cell bbox (original page pixels) with safety margin and upscale it.

    Returns None when the bbox is missing, malformed, degenerate, or lies entirely
    outside the preserved original page image, so callers can degrade safely.
    """
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    box = _safe_crop_box(
        bbox,
        page_width=page.width,
        page_height=page.height,
        margin_px=max(0, margin_px),
    )
    if box is None:
        return None

    with Image.open(page.image_path) as raw:
        region = raw.convert("RGB").crop(box)

    crop_w, crop_h = region.size
    target_w, target_h = crop_w * scale, crop_h * scale
    longest = max(target_w, target_h)
    if max_edge > 0 and longest > max_edge:
        ratio = max_edge / longest
        target_w = max(1, round(target_w * ratio))
        target_h = max(1, round(target_h * ratio))
    upscaled = region.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return encode_pil_image(upscaled)


@dataclass(frozen=True)
class _LocatedCellRef:
    page_index: int
    table_id: str
    cell_index: int
    cell: TableCell
    row_label: str
    col_header: str
    relevance_score: float

    @property
    def key(self) -> tuple[int, str, int]:
        return self.page_index, self.table_id, self.cell_index


def _cell_spans_overlap(a_start: int, a_span: int, b_start: int, b_span: int) -> bool:
    return a_start < (b_start + b_span) and b_start < (a_start + a_span)


def _select_target_cells(
    question: Question,
    located: LocatedContext,
) -> list[_LocatedCellRef]:
    q_tokens = extract_search_tokens(question.question)
    norm_q = normalize_text_for_match(question.question)

    all_refs: list[_LocatedCellRef] = []
    data_refs: list[_LocatedCellRef] = []

    for lt in located.tables:
        table = lt.table
        header_rows = table.header_row_count
        title_text = table.title or ""
        for idx, cell in enumerate(table.cells):
            is_header = header_rows > 0 and cell.row < header_rows

            left_texts: list[str] = []
            row_context_texts: list[str] = []
            col_header_texts: list[str] = []

            for other in table.cells:
                if other is cell or not other.text:
                    continue
                if _cell_spans_overlap(cell.row, cell.rowspan, other.row, other.rowspan):
                    row_context_texts.append(other.text)
                    if other.col < cell.col:
                        left_texts.append(other.text)
                if (
                    header_rows > 0
                    and other.row < header_rows
                    and _cell_spans_overlap(cell.col, cell.colspan, other.col, other.colspan)
                ):
                    col_header_texts.append(other.text)

            row_label = " ".join(left_texts) if left_texts else " ".join(row_context_texts)
            col_header = " ".join(col_header_texts)
            context_str = f"{title_text} {' '.join(row_context_texts)} {col_header}"
            score = token_overlap_score(q_tokens, extract_search_tokens(context_str))

            for label_piece in left_texts:
                norm_piece = normalize_text_for_match(label_piece)
                if len(norm_piece) >= 2 and norm_piece in norm_q:
                    score += 3.0
            for hdr_piece in col_header_texts:
                norm_hdr = normalize_text_for_match(hdr_piece)
                if len(norm_hdr) >= 2 and norm_hdr in norm_q:
                    score += 2.0

            ref = _LocatedCellRef(
                page_index=lt.page_index,
                table_id=table.table_id,
                cell_index=idx,
                cell=cell,
                row_label=row_label,
                col_header=col_header,
                relevance_score=score,
            )
            all_refs.append(ref)
            if not is_header:
                data_refs.append(ref)

    pool = data_refs if data_refs else all_refs
    if not pool:
        return []

    top_score = max(ref.relevance_score for ref in pool)
    if question.question_type == QuestionType.THINKING:
        if top_score > 0.0:
            selected = [
                ref
                for ref in pool
                if ref.relevance_score > 0.0 or ref.cell.uncertain or ref.cell.text is None
            ]
            return selected or pool
        return pool

    if top_score > 0.0:
        threshold = top_score * 0.6
        return [ref for ref in pool if ref.relevance_score >= threshold]
    return pool


def _is_high_risk_field(
    question: Question,
    target_cells: Sequence[_LocatedCellRef],
    answer: str | None,
) -> bool:
    parts = [question.question, question.table_hint or "", answer or ""]
    for ref in target_cells:
        if ref.row_label:
            parts.append(ref.row_label)
        if ref.col_header:
            parts.append(ref.col_header)
    return has_high_risk_marker("\n".join(parts))


def has_high_risk_marker(text: str) -> bool:
    """Recognize amount, date, percentage and identifier fields."""

    return any(
        pattern.search(text)
        for pattern in (
            _HIGH_RISK_AMOUNT_RE,
            _HIGH_RISK_DATE_RE,
            _HIGH_RISK_PERCENT_RE,
            _HIGH_RISK_ID_RE,
        )
    )


def _parse_decimal_token(raw: str) -> tuple[Decimal, bool] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    is_pct = stripped.endswith("%")
    body = stripped[:-1].strip() if is_pct else stripped
    body = body.replace(",", "")
    try:
        dec = Decimal(body)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    return (dec, is_pct)


def _located_source_texts(located: LocatedContext) -> list[str]:
    texts: list[str] = []
    for page in located.pages:
        if page.page_context_text:
            texts.append(page.page_context_text)
    for lt in located.tables:
        if lt.table.title:
            texts.append(lt.table.title)
        for cell in lt.table.cells:
            if cell.text:
                texts.append(cell.text)
    return texts


def _extract_json_leaves(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, bool):
        return [str(value).lower()]
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_extract_json_leaves(item))
        return out
    if isinstance(value, dict):
        out = []
        for v in value.values():
            out.extend(_extract_json_leaves(v))
        return out
    return [str(value)]


def _is_scalar_grounded(candidate: str, source_texts: Sequence[str]) -> bool:
    stripped = candidate.strip()
    if not stripped:
        return False

    parsed_ans = _parse_decimal_token(stripped)
    if parsed_ans is not None:
        ans_dec, ans_pct = parsed_ans
        for src in source_texts:
            for m in _NUMERIC_TOKEN_RE.finditer(src):
                parsed_src = _parse_decimal_token(m.group(0))
                if parsed_src is None:
                    continue
                src_dec, src_pct = parsed_src
                if ans_dec == src_dec and (not ans_pct or src_pct):
                    return True
        return False

    compact_ans = _WHITESPACE_RE.sub("", stripped).lower()
    norm_ans = normalize_text_for_match(stripped)
    for src in source_texts:
        compact_src = _WHITESPACE_RE.sub("", src).lower()
        if compact_ans and compact_ans in compact_src:
            return True
        if norm_ans and not norm_ans.isdigit():
            norm_src = normalize_text_for_match(src)
            if norm_ans in norm_src:
                return True
    return False


def _is_answer_grounded(
    question: Question,
    answer: str,
    located: LocatedContext,
) -> bool:
    source_texts = _located_source_texts(located)
    if not source_texts:
        return False

    if question.answer_format in (AnswerFormat.JSON, AnswerFormat.JSON_ARRAY):
        try:
            parsed = json.loads(answer)
        except Exception:
            return False
        leaves = _extract_json_leaves(parsed)
        return bool(leaves) and all(_is_scalar_grounded(leaf, source_texts) for leaf in leaves)

    return _is_scalar_grounded(answer, source_texts)


def _detect_triggers(
    question: Question,
    located: LocatedContext,
    target_cells: Sequence[_LocatedCellRef],
    result: QuestionResult,
) -> tuple[str, ...]:
    triggers: list[str] = []

    if any(ref.cell.uncertain or ref.cell.text is None for ref in target_cells):
        triggers.append(RerecognitionTrigger.UNCERTAIN_CELL)

    if result.status != "ok" or bool(result.validation_errors) or result.answer is None:
        triggers.append(RerecognitionTrigger.VALIDATION_FAILED)

    if _is_high_risk_field(question, target_cells, result.answer):
        if question.question_type == QuestionType.EXTRACT:
            if result.status == "ok" and result.answer is not None:
                if result.json_repaired or not _is_answer_grounded(
                    question, result.answer, located
                ):
                    triggers.append(RerecognitionTrigger.HIGH_RISK_LOW_CONFIDENCE)
        elif question.question_type == QuestionType.THINKING:
            if result.fallback_no_python or result.python_retry_count > 0 or result.json_repaired:
                triggers.append(RerecognitionTrigger.HIGH_RISK_LOW_CONFIDENCE)

    return tuple(triggers)


def _select_candidate_cells(
    target_cells: Sequence[_LocatedCellRef],
    triggers: Sequence[str],
    *,
    max_cells: int,
) -> list[_LocatedCellRef]:
    uncertain_first = sorted(
        (ref for ref in target_cells if ref.cell.uncertain or ref.cell.text is None),
        key=lambda ref: (-ref.relevance_score, ref.page_index, ref.cell.row, ref.cell.col),
    )
    if uncertain_first:
        return uncertain_first[:max_cells]
    if (
        RerecognitionTrigger.VALIDATION_FAILED in triggers
        or RerecognitionTrigger.HIGH_RISK_LOW_CONFIDENCE in triggers
    ):
        rest = sorted(
            target_cells,
            key=lambda ref: (-ref.relevance_score, ref.page_index, ref.cell.row, ref.cell.col),
        )
        return rest[:max_cells]
    return []


def _parse_vision_cell_response(raw_content: str) -> tuple[str | None, bool]:
    cleaned = strip_json_fences(raw_content)
    try:
        parsed = json.loads(cleaned)
    except Exception:
        text = cleaned.strip()
        if not text or text.lower() in {"null", "none"}:
            return (None, True)
        return (text, False)

    if isinstance(parsed, dict):
        raw_text = parsed.get("text")
        if raw_text is None:
            new_text: str | None = None
        else:
            stripped = str(raw_text).strip()
            new_text = stripped if stripped else None
        still_uncertain = bool(parsed.get("uncertain", new_text is None))
        return (new_text, still_uncertain)

    if parsed is None:
        return (None, True)
    text_val = str(parsed).strip()
    return (text_val, False) if text_val else (None, True)


def _update_cell_in_artifacts(
    artifacts: Sequence[PageArtifact],
    ref: _LocatedCellRef,
    *,
    new_text: str | None,
    uncertain: bool,
) -> list[PageArtifact]:
    updated_pages: list[PageArtifact] = []
    for page in artifacts:
        if page.page_index != ref.page_index:
            updated_pages.append(page)
            continue
        updated_tables: list[TableGrid] = []
        for table in page.tables:
            if table.table_id != ref.table_id:
                updated_tables.append(table)
                continue
            new_cells = list(table.cells)
            target = new_cells[ref.cell_index]
            new_cells[ref.cell_index] = target.model_copy(
                update={"text": new_text, "uncertain": uncertain}
            )
            updated_tables.append(table.model_copy(update={"cells": new_cells}))
        updated_pages.append(page.model_copy(update={"tables": updated_tables}))
    return updated_pages


class LocalRerecognizer:
    """Bbox-driven 2x/4x local crop visual re-recognition and write-back loop."""

    def __init__(
        self,
        gateway: ModelGateway,
        *,
        enabled: bool | None = True,
        max_attempts: int = 2,
        margin_px: int = 8,
        max_cells_per_round: int = 3,
        max_edge: int = DEFAULT_CROP_MAX_EDGE,
        locator: TableLocator | None = None,
        system_prompt: str = DEFAULT_LOCAL_RERECOGNITION_SYSTEM_PROMPT,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
        if margin_px < 0:
            raise ValueError(f"margin_px must be >= 0, got {margin_px}")
        if max_cells_per_round < 1:
            raise ValueError(f"max_cells_per_round must be >= 1, got {max_cells_per_round}")
        self._enabled = enabled
        self._gateway = gateway
        self._max_attempts = max_attempts
        self._margin_px = margin_px
        self._max_cells_per_round = max_cells_per_round
        self._max_edge = max_edge
        self._locator = locator or TableLocator()
        self._system_prompt = system_prompt

    def _crops(
        self,
        refs: Sequence[_LocatedCellRef],
        pages: dict[int, PreparedPage],
        scale: int,
    ) -> Iterator[tuple[_LocatedCellRef, EncodedImage]]:
        for ref in refs:
            page = pages.get(ref.page_index)
            if page is None:
                continue
            crop = crop_cell_image(
                page,
                ref.cell.bbox,
                scale=scale,
                margin_px=self._margin_px,
                max_edge=self._max_edge,
            )
            if crop is not None:
                yield ref, crop

    def _read_cell(
        self,
        question: Question,
        ref: _LocatedCellRef,
        crop: EncodedImage,
        scale: int,
    ) -> tuple[str | None, bool] | None:
        user_prompt = "\n".join(
            [
                f"DocumentKey: {question.document_key}",
                f"TableID: {ref.table_id}",
                f"Row: {ref.cell.row}",
                f"Col: {ref.cell.col}",
                f"RowLabel: {ref.row_label}",
                f"ColHeader: {ref.col_header}",
                f"PreviousText: {ref.cell.text if ref.cell.text is not None else 'null'}",
                f"CropScale: {scale}x",
            ]
        )
        try:
            response = self._gateway.invoke(
                model_role=ModelRole.VISION_VERIFY,
                system_prompt=self._system_prompt,
                user_prompt=user_prompt,
                images=[crop],
                stage=LOCAL_RERECOGNITION_STAGE,
                document_key=question.document_key,
                question_id=question.id,
            )
        except (ComplianceError, BudgetExceededError):
            raise
        except Exception:
            return None
        return _parse_vision_cell_response(response.content)

    def verify_and_refine(
        self,
        *,
        question: Question,
        artifacts: PageArtifact | Sequence[PageArtifact],
        preserved_pages: Sequence[PreparedPage],
        initial_result: QuestionResult,
        re_solve: Callable[[Sequence[PageArtifact]], QuestionResult],
    ) -> QuestionResult:
        """Inspect triggers, crop 2x/4x from original images via VISION_VERIFY, and re-solve."""
        result, _ = self.refine_with_evidence(
            question=question, artifacts=artifacts, preserved_pages=preserved_pages,
            initial_result=initial_result, re_solve=re_solve,
        )
        return result

    def refine_with_evidence(
        self,
        *,
        question: Question,
        artifacts: PageArtifact | Sequence[PageArtifact],
        preserved_pages: Sequence[PreparedPage],
        initial_result: QuestionResult,
        re_solve: Callable[[Sequence[PageArtifact]], QuestionResult],
    ) -> tuple[QuestionResult, Sequence[PageArtifact]]:
        """Return the accepted answer and the exact table evidence used to derive it."""
        original_pages = [artifacts] if isinstance(artifacts, PageArtifact) else artifacts
        if initial_result.raw_answer is not None and self._enabled is not True:
            if self._enabled is False or all(
                check.final_passed for check in initial_result.subtotal_checks
            ):
                return initial_result, original_pages

        working_artifacts = list(original_pages)
        located = self._locator.locate(question, working_artifacts)
        reviews = AnswerValidator.review_subtotals(located)

        def outcomes() -> tuple[TableSubtotalOutcome, ...]:
            return tuple(review.outcome(page) for (page, _), review in reviews.items())

        if self._enabled is False:
            return initial_result.model_copy(update={"subtotal_checks": outcomes()}), original_pages

        pages_by_index = {page.page_index: page for page in preserved_pages}
        attempts_done = 0
        best_pages = original_pages
        best_result = initial_result
        current_result = initial_result
        all_triggers: list[str] = []
        skip_reason = None
        last_solved_pages = working_artifacts
        confirmed: set[tuple[int, str, int]] = set()
        for attempt in range(1, self._max_attempts + 1):
            suspects: list[_LocatedCellRef] = []
            for artifact in working_artifacts:
                for table in artifact.tables:
                    review = reviews.get((artifact.page_index, table.table_id))
                    if review is not None:
                        suspects.extend(
                            _LocatedCellRef(
                                artifact.page_index,
                                table.table_id,
                                index,
                                table.cells[index],
                                "",
                                "",
                                0.0,
                            )
                            for index in review.suspects
                        )
            # With only one failed equation several cells are equally plausible.
            suspects.sort(key=lambda ref: ref.key in confirmed)
            scale = 2 if attempt == 1 else 4
            crops = list(
                islice(self._crops(suspects, pages_by_index, scale), self._max_cells_per_round)
            )
            subtotal_cells = {ref.key for ref, _ in crops}
            triggers: list[str] = [RerecognitionTrigger.SUBTOTAL_MISMATCH] if suspects else []
            candidates = suspects
            if self._enabled and question.question_type in (
                QuestionType.EXTRACT,
                QuestionType.THINKING,
            ):
                targets = _select_target_cells(question, located)
                answer_triggers = _detect_triggers(question, located, targets, current_result)
                triggers.extend(answer_triggers)
                available = self._max_cells_per_round - len(crops)
                if answer_triggers and available:
                    answer_candidates = [
                        ref
                        for ref in _select_candidate_cells(
                            targets,
                            answer_triggers,
                            max_cells=self._max_cells_per_round,
                        )
                        if ref.key not in subtotal_cells
                        and (not subtotal_cells or ref.cell.uncertain or ref.cell.text is None)
                    ]
                    candidates = [*suspects, *answer_candidates]
                    crops.extend(
                        islice(self._crops(answer_candidates, pages_by_index, scale), available)
                    )
            if not triggers:
                break
            all_triggers.extend(triggers)
            if not crops:
                if not candidates:
                    skip_reason = RerecognitionSkipReason.NO_TARGET_CELLS
                elif any(ref.page_index in pages_by_index for ref in candidates):
                    skip_reason = RerecognitionSkipReason.NO_USABLE_BBOX
                else:
                    skip_reason = RerecognitionSkipReason.MISSING_PRESERVED_PAGE
                break

            any_invoked = False
            for ref, crop in crops:
                reading = self._read_cell(question, ref, crop, scale)
                if reading is None:
                    continue
                any_invoked = True
                new_text, still_uncertain = reading
                if ref.key in subtotal_cells:
                    if new_text is None or still_uncertain:
                        continue
                    if new_text == ref.cell.text:
                        confirmed.add(ref.key)
                if new_text is not None or still_uncertain != ref.cell.uncertain:
                    working_artifacts = _update_cell_in_artifacts(
                        working_artifacts,
                        ref,
                        new_text=new_text,
                        uncertain=still_uncertain,
                    )

            if not any_invoked:
                skip_reason = RerecognitionSkipReason.VISION_VERIFY_ERROR
                break

            attempts_done += 1
            accepted_pages: list[PageArtifact] = []
            newly_balanced = False
            for artifact in working_artifacts:
                tables = []
                for table in artifact.tables:
                    review = reviews.get((artifact.page_index, table.table_id))
                    if review is not None:
                        was_balanced = review.final_passed
                        table = review.consider(table)
                        newly_balanced |= review.final_passed and not was_balanced
                    tables.append(table)
                accepted_pages.append(artifact.model_copy(update={"tables": tables}))
            if subtotal_cells and accepted_pages == last_solved_pages:
                continue
            current_result = re_solve(accepted_pages)
            last_solved_pages = accepted_pages
            # A validated correction invalidates answers derived from the misread view.
            if (
                newly_balanced
                or current_result.status == "ok"
                or (initial_result.status != "ok" and best_result.status != "ok")
            ):
                best_pages = accepted_pages
                best_result = current_result
            located = self._locator.locate(question, accepted_pages)

        corrected = (
            best_result.status == "ok"
            and best_result.answer is not None
            and (initial_result.status != "ok" or best_result.answer != initial_result.answer)
        )
        return best_result.model_copy(
            update={
                "subtotal_checks": outcomes(),
                "local_rerecognition_attempts": attempts_done,
                "local_rerecognition_triggers": tuple(dict.fromkeys(all_triggers)),
                "local_rerecognition_corrected": corrected,
                "local_rerecognition_skip_reason": skip_reason,
                "vision_verified": best_result.vision_verified or (attempts_done > 0),
            }
        ), best_pages
