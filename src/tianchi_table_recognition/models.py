"""Core domain models aligned with GLOSSARY.md."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class QuestionType(StrEnum):
    """Supported evaluation question categories."""

    EXTRACT = "extract"
    THINKING = "thinking"
    STRUCTURE = "structure"


class AnswerFormat(StrEnum):
    """Expected output contract for a Question."""

    STRING = "string"
    NUMBER = "number"
    JSON = "json"
    JSON_ARRAY = "json_array"


class ModelRole(StrEnum):
    """Logical inference capabilities mapped to compliant Qwen models."""

    VISION_EXTRACT = "vision_extract"
    OCR = "ocr"
    VISION_VERIFY = "vision_verify"
    VISION_TRIAGE = "vision_triage"
    TEXT_REASON = "text_reason"


class ExtractionStrategy(StrEnum):
    VLM = "vlm"
    OCR_VLM = "ocr_vlm"


class TriageMode(StrEnum):
    """Stage 1 document triage/extraction mode."""

    SINGLE_IMAGE = "single_image"
    SHORT_DOCUMENT = "short_document"
    NATIVE_TEXT = "native_text"
    VISION_TRIAGE = "vision_triage"


class SolverPath(StrEnum):
    """Stage 2 execution path recorded on QuestionResult."""

    EXTRACT = "extract"
    CONFIDENCE_VOTE = "confidence_vote"
    THINKING_PYTHON = "thinking_python"
    FALLBACK_NO_PYTHON = "fallback_no_python"
    STRUCTURE_DETERMINISTIC = "structure_deterministic"
    STRUCTURE_VISION_VERIFY = "structure_vision_verify"


class RunStage(StrEnum):
    """Execution scope of a pipeline Run."""

    ALL = "all"
    STAGE1 = "stage1"
    STAGE2 = "stage2"


class RunStatus(StrEnum):
    """Lifecycle status of a persisted pipeline Run."""

    RUNNING = "running"
    COMPLETED = "completed"
    STAGE1_COMPLETED = "stage1_completed"
    BUDGET_EXCEEDED = "budget_exceeded"
    INTERRUPTED = "interrupted"


class Question(BaseModel):
    """Single evaluation item stripped of original Source Document filenames."""

    model_config = ConfigDict(frozen=True)

    id: str
    document_key: str
    question_type: QuestionType
    question: str
    table_hint: str | None = None
    answer_format: AnswerFormat

    def input_fingerprint(self, document_hash: str) -> str:
        """Identify the normalized question and the full content hash of its evidence."""
        fields = self.model_dump(mode="json", exclude={"id", "document_key"})
        fields["document_hash"] = document_hash
        data = json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


class NormalizationWarning(BaseModel):
    """Structured warning emitted when an out-of-enum question_type is normalized."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    raw_question_type: str
    normalized_question_type: QuestionType
    reason: str


class SourceDocumentRef(BaseModel):
    """Local mapping from anonymous DocumentKey back to Source Document on disk.

    Kept strictly out of model prompts, transport payloads, and PageArtifact caches.
    """

    model_config = ConfigDict(frozen=True)

    document_key: str
    document_hash: str
    source_path: Path
    file_name: str
    media_type: str


class TableCell(BaseModel):
    """Single cell within a TableGrid."""

    model_config = ConfigDict(frozen=True)

    row: int = Field(ge=0)
    col: int = Field(ge=0)
    rowspan: int = Field(default=1, ge=1)
    colspan: int = Field(default=1, ge=1)
    text: str | None = None
    bbox: list[float] | None = None
    uncertain: bool = False


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _bbox_corners(bbox: Sequence[float]) -> list[tuple[float, float]]:
    if len(bbox) != 4:
        raise ValueError(f"Expected bbox of length 4, got {len(bbox)}")
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


class PageCoordinateTransform(BaseModel):
    """Reversible geometric transform between original and preprocessed page coordinates."""

    model_config = ConfigDict(frozen=True)

    original_width: int = Field(gt=0)
    original_height: int = Field(gt=0)
    rotated_width: int = Field(gt=0)
    rotated_height: int = Field(gt=0)
    deskewed_width: int = Field(gt=0)
    deskewed_height: int = Field(gt=0)
    processed_width: int = Field(gt=0)
    processed_height: int = Field(gt=0)
    rotation_cw_degrees: Literal[0, 90, 180, 270] = 0
    deskew_angle_degrees: float = 0.0
    scale_factor: float = Field(default=1.0, gt=0.0)

    @classmethod
    def identity(cls, width: int, height: int) -> PageCoordinateTransform:
        """Create an identity coordinate transform for an unmodified page."""
        return cls(
            original_width=width,
            original_height=height,
            rotated_width=width,
            rotated_height=height,
            deskewed_width=width,
            deskewed_height=height,
            processed_width=width,
            processed_height=height,
        )

    def _rotate_cw_point(self, x: float, y: float) -> tuple[float, float]:
        w0 = float(self.original_width)
        h0 = float(self.original_height)
        if self.rotation_cw_degrees == 0:
            return (x, y)
        if self.rotation_cw_degrees == 90:
            return (h0 - y, x)
        if self.rotation_cw_degrees == 180:
            return (w0 - x, h0 - y)
        return (y, w0 - x)

    def _inverse_rotate_cw_point(self, x1: float, y1: float) -> tuple[float, float]:
        w0 = float(self.original_width)
        h0 = float(self.original_height)
        if self.rotation_cw_degrees == 0:
            return (x1, y1)
        if self.rotation_cw_degrees == 90:
            return (y1, h0 - x1)
        if self.rotation_cw_degrees == 180:
            return (w0 - x1, h0 - y1)
        return (w0 - y1, x1)

    def _deskew_forward(self, x1: float, y1: float) -> tuple[float, float]:
        if abs(self.deskew_angle_degrees) < 1e-9:
            return (x1, y1)
        rad = math.radians(self.deskew_angle_degrees)
        c, s = math.cos(rad), math.sin(rad)
        dx = x1 - self.rotated_width / 2.0
        dy = y1 - self.rotated_height / 2.0
        return (
            self.deskewed_width / 2.0 + dx * c + dy * s,
            self.deskewed_height / 2.0 - dx * s + dy * c,
        )

    def _deskew_inverse(self, x2: float, y2: float) -> tuple[float, float]:
        if abs(self.deskew_angle_degrees) < 1e-9:
            return (x2, y2)
        rad = math.radians(self.deskew_angle_degrees)
        c, s = math.cos(rad), math.sin(rad)
        dx = x2 - self.deskewed_width / 2.0
        dy = y2 - self.deskewed_height / 2.0
        return (
            self.rotated_width / 2.0 + dx * c - dy * s,
            self.rotated_height / 2.0 + dx * s + dy * c,
        )

    def map_original_point_to_processed(self, x: float, y: float) -> tuple[float, float]:
        """Map a point from original page coordinates into processed page coordinates."""
        x1, y1 = self._rotate_cw_point(x, y)
        x2, y2 = self._deskew_forward(x1, y1)
        sx = self.processed_width / self.deskewed_width
        sy = self.processed_height / self.deskewed_height
        return (x2 * sx, y2 * sy)

    def map_processed_point_to_original(self, x: float, y: float) -> tuple[float, float]:
        """Map a point from processed page coordinates back to original page coordinates."""
        sx = self.processed_width / self.deskewed_width
        sy = self.processed_height / self.deskewed_height
        x2, y2 = x / sx, y / sy
        x1, y1 = self._deskew_inverse(x2, y2)
        return self._inverse_rotate_cw_point(x1, y1)

    def _transform_bbox(
        self,
        bbox: Sequence[float],
        point_fn: Callable[[float, float], tuple[float, float]],
        bound_w: int,
        bound_h: int,
    ) -> tuple[float, float, float, float]:
        mapped = [point_fn(px, py) for px, py in _bbox_corners(bbox)]
        xs = [pt[0] for pt in mapped]
        ys = [pt[1] for pt in mapped]
        return (
            round(_clamp(min(xs), 0.0, float(bound_w)), 2),
            round(_clamp(min(ys), 0.0, float(bound_h)), 2),
            round(_clamp(max(xs), 0.0, float(bound_w)), 2),
            round(_clamp(max(ys), 0.0, float(bound_h)), 2),
        )

    def map_processed_bbox_to_original(
        self, bbox: Sequence[float]
    ) -> tuple[float, float, float, float]:
        """Map a processed-page bbox [x1, y1, x2, y2] back into clamped original coordinates."""
        return self._transform_bbox(
            bbox,
            self.map_processed_point_to_original,
            self.original_width,
            self.original_height,
        )

    def map_original_bbox_to_processed(
        self, bbox: Sequence[float]
    ) -> tuple[float, float, float, float]:
        """Map an original-page bbox [x1, y1, x2, y2] into clamped processed coordinates."""
        return self._transform_bbox(
            bbox,
            self.map_original_point_to_processed,
            self.processed_width,
            self.processed_height,
        )


class ImageQualityMetrics(BaseModel):
    """Measured resolution, contrast, and illumination shadow metrics for a page image."""

    model_config = ConfigDict(frozen=True)

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    min_edge: int = Field(gt=0)
    max_edge: int = Field(gt=0)
    background_luminance: float
    foreground_luminance: float
    fg_bg_contrast: float
    shadow_range: float
    is_low_resolution: bool
    is_low_contrast: bool
    has_shadow: bool


class PagePreprocessingMetadata(BaseModel):
    """Recorded Layer 1 image quality routing actions and coordinate transform for a page."""

    model_config = ConfigDict(frozen=True)

    enhancement_enabled: bool = False
    rotation_cw_degrees: Literal[0, 90, 180, 270] = 0
    deskew_angle_degrees: float = 0.0
    scale_factor: float = Field(default=1.0, gt=0.0)
    shadow_removal_applied: bool = False
    clahe_applied: bool = False
    operations_applied: tuple[str, ...] = ()
    quality_metrics: ImageQualityMetrics | None = None
    coordinate_transform: PageCoordinateTransform


class TableRegion(BaseModel):
    """Detected table area within a page, defined by its bounding box and crop dimensions."""

    model_config = ConfigDict(frozen=True)

    region_id: str
    bbox: tuple[float, float, float, float]
    original_page_bbox: tuple[float, float, float, float]
    crop_width: int = Field(gt=0)
    crop_height: int = Field(gt=0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    detection_method: str

    def map_region_point_to_processed(self, x: float, y: float) -> tuple[float, float]:
        """Map a point in cropped TableRegion coordinates to processed page coordinates."""
        cx = _clamp(float(x), 0.0, float(self.crop_width))
        cy = _clamp(float(y), 0.0, float(self.crop_height))
        return (self.bbox[0] + cx, self.bbox[1] + cy)

    def map_region_bbox_to_processed(
        self, bbox: Sequence[float]
    ) -> tuple[float, float, float, float]:
        """Map a bbox in cropped TableRegion coordinates to processed page coordinates."""
        if len(bbox) != 4:
            raise ValueError(f"Expected bbox of length 4, got {len(bbox)}")
        x1, y1 = self.map_region_point_to_processed(bbox[0], bbox[1])
        x2, y2 = self.map_region_point_to_processed(bbox[2], bbox[3])
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def map_region_point_to_original(
        self, x: float, y: float, transform: PageCoordinateTransform
    ) -> tuple[float, float]:
        """Map a point in cropped TableRegion coordinates back to original page coordinates."""
        px, py = self.map_region_point_to_processed(x, y)
        return transform.map_processed_point_to_original(px, py)

    def map_region_bbox_to_original(
        self, bbox: Sequence[float], transform: PageCoordinateTransform
    ) -> tuple[float, float, float, float]:
        """Map a bbox in cropped TableRegion coordinates back to original page coordinates."""
        proc_bbox = self.map_region_bbox_to_processed(bbox)
        return transform.map_processed_bbox_to_original(proc_bbox)


class TableGrid(BaseModel):
    """Structured grid representation of a single table on a page."""

    model_config = ConfigDict(frozen=True)

    table_id: str
    title: str | None = None
    row_count: int = Field(ge=0)
    col_count: int = Field(ge=0)
    header_row_count: int = Field(default=1, ge=0)
    cells: list[TableCell] = Field(default_factory=list)
    region_id: str | None = None
    region_bbox: list[float] | None = None


class PageArtifact(BaseModel):
    """Cached stage-1 extraction output for a single page of a Source Document."""

    model_config = ConfigDict(frozen=True)

    document_key: str
    document_hash: str
    page_index: int = Field(default=0, ge=0)
    page_context_text: str = ""
    tables: list[TableGrid] = Field(default_factory=list)
    stage: str
    stage_version: str
    model_id: str
    prompt_hash: str
    render_dpi: int | None = None
    preprocessing_hash: str | None = None
    preprocessing: PagePreprocessingMetadata | None = None
    table_regions: list[TableRegion] = Field(default_factory=list)


class TableSubtotalOutcome(BaseModel):
    """Table-level evidence retained in the per-question Run checkpoint."""

    model_config = ConfigDict(frozen=True)

    page_index: int
    table_id: str
    initial_passed: bool
    final_passed: bool


class VerificationMode(StrEnum):
    OFF = "off"
    SAMPLE = "sample"
    CROSS_MODEL = "cross-model"


class VoteFallback(StrEnum):
    PRIMARY = "primary"
    VERIFIER = "verifier"


class ConfidenceLevel(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ConfidenceDecision(BaseModel):
    """Evidence used to route the primary answer, retained in the question checkpoint."""

    model_config = ConfigDict(frozen=True)

    level: ConfidenceLevel
    reasons: tuple[str, ...]
    uncertain_cell_ratio: float | None = None
    mode: VerificationMode = VerificationMode.OFF
    additional_samples: int = 0
    majority: bool | None = None
    selected_sample: int = 0
    warning: Literal["low_self_consistency"] | None = None
    budget_stop: str | None = None


class QuestionResult(BaseModel):
    """Per-Question execution outcome within a Run."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    input_fingerprint: str | None = None
    document_key: str
    question_type: QuestionType
    answer_format: AnswerFormat
    status: Literal["ok", "failed"]
    answer: str | None = None
    error: str | None = None
    raw_answer: str | None = None
    validation_errors: tuple[str, ...] = ()
    json_repaired: bool = False
    solver_path: SolverPath | None = None
    fallback_no_python: bool = False
    python_retry_count: int = Field(default=0, ge=0)
    vision_verified: bool = False
    local_rerecognition_attempts: int = Field(default=0, ge=0)
    local_rerecognition_triggers: tuple[str, ...] = ()
    local_rerecognition_corrected: bool = False
    local_rerecognition_skip_reason: str | None = None
    subtotal_checks: tuple[TableSubtotalOutcome, ...] = ()
    confidence: ConfidenceDecision | None = None
