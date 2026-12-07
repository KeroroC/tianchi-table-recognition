"""Stage 1 single-image extraction and atomic PageArtifact disk cache."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from tianchi_table_recognition.gateway import OCR_TASK, EncodedImage, ModelGateway
from tianchi_table_recognition.image_quality import (
    ImageEnhancementConfig,
    ProcessedPageImage,
    encode_pil_image,
    preprocess_page_image,
)
from tianchi_table_recognition.io_utils import atomic_write_text
from tianchi_table_recognition.layout import LayoutAnalysisConfig, detect_table_regions
from tianchi_table_recognition.models import (
    ExtractionStrategy,
    ModelRole,
    PageArtifact,
    PageCoordinateTransform,
    PagePreprocessingMetadata,
    Question,
    SourceDocumentRef,
    TableCell,
    TableGrid,
    TableRegion,
    TriageMode,
)
from tianchi_table_recognition.ocr import OcrResult, align_ocr_text
from tianchi_table_recognition.preprocessing import (
    PDF_MEDIA_TYPE,
    SUPPORTED_IMAGE_MEDIA_TYPES,
    OriginalPageStore,
    PreparedPage,
    encode_prepared_page,
    inspect_pdf,
)
from tianchi_table_recognition.text_matching import strip_json_fences
from tianchi_table_recognition.triage import TriageCacheMissError, triage_long_pdf

DEFAULT_STAGE1_SYSTEM_PROMPT = (
    "You are an expert multimodal table structure and content extractor. "
    "Output strict valid JSON only, with no commentary."
)

DEFAULT_STAGE1_USER_PROMPT = (
    "Extract all page context text and every table on this page as JSON with keys "
    "'page_context_text' and 'tables'. Each table must include 'table_id', 'title', "
    "'row_count', 'col_count', 'header_row_count', and 'cells' (each cell having "
    "'row', 'col', 'rowspan', 'colspan', 'text', 'bbox', 'uncertain'). "
    "If any cell text is blurry or illegible, set 'text' to null and 'uncertain' to true; "
    "never guess."
)

class Stage1ExtractionError(RuntimeError):
    """Raised when Stage 1 extraction output cannot be parsed into a PageArtifact."""


class Stage1CacheMissError(FileNotFoundError):
    """Raised when Stage 1 cache_only=True encounters a missing PageArtifact or triage cache."""


class _RawPagePayload(BaseModel):
    page_context_text: str = ""
    tables: list[TableGrid] = Field(default_factory=list)


STAGE1_ENHANCED_VERSION = "2.0"


class Stage1PreprocessingOptions(BaseModel):
    """Opt-in Layer 1 enhancement and Layer 2 TableRegion layout cropping options."""

    model_config = ConfigDict(frozen=True)

    enable_image_enhancement: bool = False
    enable_table_region_crop: bool = False
    enhancement: ImageEnhancementConfig = Field(default_factory=ImageEnhancementConfig)
    layout: LayoutAnalysisConfig = Field(default_factory=LayoutAnalysisConfig)

    @property
    def is_enabled(self) -> bool:
        """Return True if either Layer 1 enhancement or Layer 2 cropping is enabled."""
        return self.enable_image_enhancement or self.enable_table_region_crop

    def effective_stage_version(self, base_version: str) -> str:
        """Return isolated stage version when Layer 1 or Layer 2 preprocessing is active."""
        if not self.is_enabled:
            return base_version
        if base_version == "1.0":
            return STAGE1_ENHANCED_VERSION
        return f"{base_version}+v2"

    def cache_fingerprint(self) -> str | None:
        """Compute deterministic parameter hash isolating Stage 1 cache entries."""
        if not self.is_enabled:
            return None
        payload: dict[str, Any] = {
            "enable_image_enhancement": self.enable_image_enhancement,
            "enable_table_region_crop": self.enable_table_region_crop,
        }
        if self.enable_image_enhancement:
            payload["enhancement"] = self.enhancement.model_dump(mode="json")
        if self.enable_table_region_crop:
            payload["layout"] = self.layout.model_dump(mode="json")
        raw = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CacheKey:
    """Deterministic cache key isolating Stage 1 artifacts by content, model, and prompt."""

    document_hash: str
    stage: str
    stage_version: str
    model_id: str
    prompt_hash: str
    page_index: int = 0
    render_dpi: int | None = None
    preprocessing_hash: str | None = None

    def digest(self) -> str:
        """Compute deterministic SHA-256 hex digest of all key components."""
        payload_dict: dict[str, Any] = {
            "document_hash": self.document_hash,
            "stage": self.stage,
            "stage_version": self.stage_version,
            "model_id": self.model_id,
            "prompt_hash": self.prompt_hash,
            "page_index": self.page_index,
            "render_dpi": self.render_dpi,
        }
        if self.preprocessing_hash is not None:
            payload_dict["preprocessing_hash"] = self.preprocessing_hash
        payload = json.dumps(payload_dict, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def matches(self, artifact: PageArtifact) -> bool:
        """Return True if artifact metadata matches every component of this key."""
        return (
            artifact.document_hash == self.document_hash
            and artifact.stage == self.stage
            and artifact.stage_version == self.stage_version
            and artifact.model_id == self.model_id
            and artifact.prompt_hash == self.prompt_hash
            and artifact.page_index == self.page_index
            and artifact.render_dpi == self.render_dpi
            and artifact.preprocessing_hash == self.preprocessing_hash
        )


class PageArtifactCache:
    """Atomic disk cache for page-level Stage 1 PageArtifact objects."""

    def __init__(self, cache_dir: Path) -> None:
        self._root = cache_dir / "page_artifacts"

    @property
    def cache_dir(self) -> Path:
        """Root cache directory containing page_artifacts and related caches."""
        return self._root.parent

    def path_for(self, key: CacheKey) -> Path:
        """Return deterministic file path for a CacheKey."""
        return self._root / f"{key.document_hash[:16]}_p{key.page_index}_{key.digest()[:16]}.json"

    def get(self, key: CacheKey) -> PageArtifact | None:
        """Load cached PageArtifact if present and key metadata matches."""
        path = self.path_for(key)
        if not path.is_file():
            return None
        artifact = PageArtifact.model_validate_json(path.read_text(encoding="utf-8"))
        return artifact if key.matches(artifact) else None

    def put(self, key: CacheKey, artifact: PageArtifact) -> Path:
        """Atomically persist PageArtifact to disk via temp file + fsync + replace."""
        target = self.path_for(key)
        return atomic_write_text(target, artifact.model_dump_json(indent=2))


class PageExtractor(Protocol):
    """Pluggable Stage 1 page extraction strategy interface."""

    @property
    def stage(self) -> str: ...

    @property
    def stage_version(self) -> str: ...

    @property
    def prompt_hash(self) -> str: ...

    def extract_page(
        self,
        *,
        document_key: str,
        document_hash: str,
        image: EncodedImage,
        page_index: int = 0,
        render_dpi: int | None = None,
    ) -> PageArtifact: ...


class VisionPageExtractor:
    """Default Stage 1 extractor invoking ModelRole.VISION_EXTRACT via ModelGateway."""

    STAGE_NAME = "stage1_page_extract"
    STAGE_VERSION = "1.0"

    def __init__(
        self,
        gateway: ModelGateway,
        *,
        system_prompt: str = DEFAULT_STAGE1_SYSTEM_PROMPT,
        prompt_template: str = DEFAULT_STAGE1_USER_PROMPT,
    ) -> None:
        self._gateway = gateway
        self._system_prompt = system_prompt
        self._prompt_template = prompt_template
        prompt_material = f"{system_prompt}\n---\n{prompt_template}"
        self._prompt_hash = hashlib.sha256(prompt_material.encode("utf-8")).hexdigest()[:16]

    @property
    def stage(self) -> str:
        """Stage identifier included in cache keys."""
        return self.STAGE_NAME

    @property
    def stage_version(self) -> str:
        """Stage schema/logic version included in cache keys."""
        return self.STAGE_VERSION

    @property
    def prompt_hash(self) -> str:
        """Hash of the extraction prompt included in cache keys."""
        return self._prompt_hash

    def extract_page(
        self,
        *,
        document_key: str,
        document_hash: str,
        image: EncodedImage,
        page_index: int = 0,
        render_dpi: int | None = None,
    ) -> PageArtifact:
        """Invoke VISION_EXTRACT for a single page image and parse a PageArtifact."""
        model_id = self._gateway.model_for_role(ModelRole.VISION_EXTRACT)
        user_prompt = (
            f"DocumentKey: {document_key}, page_index: {page_index}.\n"
            f"{self._prompt_template}"
        )
        response = self._gateway.invoke(
            model_role=ModelRole.VISION_EXTRACT,
            system_prompt=self._system_prompt,
            user_prompt=user_prompt,
            images=[image],
            stage=self.STAGE_NAME,
            document_key=document_key,
        )
        cleaned = strip_json_fences(response.content)
        try:
            payload = _RawPagePayload.model_validate_json(cleaned)
        except Exception as exc:
            raise Stage1ExtractionError(
                f"Failed to parse Stage 1 PageArtifact JSON for {document_key} p{page_index}: {exc}"
            ) from exc

        return PageArtifact(
            document_key=document_key,
            document_hash=document_hash,
            page_index=page_index,
            page_context_text=payload.page_context_text,
            tables=payload.tables,
            stage=self.STAGE_NAME,
            stage_version=self.STAGE_VERSION,
            model_id=model_id,
            prompt_hash=self._prompt_hash,
            render_dpi=render_dpi,
        )


class OcrVlmPageExtractor(VisionPageExtractor):
    """Extract cell geometry with Qwen-VL and fill it with localized OCR text."""

    STAGE_NAME = "stage1_ocr_vlm"

    def __init__(self, gateway: ModelGateway) -> None:
        super().__init__(
            gateway,
            system_prompt="You extract table geometry. Return strict JSON only.",
            prompt_template=(
                "Return page_context_text (text outside cells) and tables. Each table has "
                "table_id, title, row_count, col_count, header_row_count and cells. Each cell "
                "has zero-based row and col, rowspan, colspan and bbox [left, top, right, "
                "bottom] in thousandths of the supplied image, origin top-left. Normalize x "
                "as 1000*x/image_width and y as 1000*y/image_height. Return one box "
                "covering the entire merged cell at its anchor. Omit cell text. Only set "
                "uncertain if the geometry is uncertain."
            ),
        )
        ocr_model = gateway.model_for_role(ModelRole.OCR)
        material = f"{self._prompt_hash}|{OCR_TASK}|{ocr_model}"
        self._prompt_hash = hashlib.sha256(material.encode()).hexdigest()[:16]

    def extract_page(
        self,
        *,
        document_key: str,
        document_hash: str,
        image: EncodedImage,
        page_index: int = 0,
        render_dpi: int | None = None,
    ) -> PageArtifact:
        artifact = super().extract_page(
            document_key=document_key,
            document_hash=document_hash,
            image=image,
            page_index=page_index,
            render_dpi=render_dpi,
        )
        if not artifact.tables:
            return artifact
        response = self._gateway.invoke(
            model_role=ModelRole.OCR,
            images=[image],
            stage=self.stage,
            system_prompt="",
            user_prompt="",
            document_key=document_key,
        )
        try:
            ocr = OcrResult.model_validate_json(response.content)
        except ValueError as exc:
            raise Stage1ExtractionError(
                f"Invalid OCR result for {document_key} p{page_index}"
            ) from exc
        pixel_tables = [self._in_image_pixels(table, image) for table in artifact.tables]
        return artifact.model_copy(update={"tables": align_ocr_text(pixel_tables, ocr)})

    @staticmethod
    def _in_image_pixels(table: TableGrid, image: EncodedImage) -> TableGrid:
        cells = []
        for cell in table.cells:
            bbox = cell.bbox
            pixels = None
            if bbox is not None and len(bbox) == 4:
                left, top, right, bottom = bbox
                if 0 <= left < right <= 1000 and 0 <= top < bottom <= 1000:
                    pixels = [
                        left * image.width / 1000,
                        top * image.height / 1000,
                        right * image.width / 1000,
                        bottom * image.height / 1000,
                    ]
            cells.append(cell.model_copy(update={"bbox": pixels}))
        return table.model_copy(update={"cells": cells})


class DocumentExtractionResult(BaseModel):
    """Page-atomic Stage 1 extraction outputs for a single Source Document."""

    model_config = ConfigDict(frozen=True)

    document_key: str
    page_count: int = Field(ge=1)
    triage_mode: TriageMode
    artifacts: tuple[PageArtifact, ...]
    preserved_pages: tuple[PreparedPage, ...]
    candidate_pages: tuple[int, ...]


def _remap_cells_with_transform(
    cells: Sequence[TableCell],
    transform: PageCoordinateTransform,
    *,
    region: TableRegion | None = None,
) -> list[TableCell]:
    remapped: list[TableCell] = []
    for cell in cells:
        if cell.bbox is not None and len(cell.bbox) == 4:
            if region is not None:
                orig_bbox = region.map_region_bbox_to_original(cell.bbox, transform)
            else:
                orig_bbox = transform.map_processed_bbox_to_original(cell.bbox)
            remapped.append(cell.model_copy(update={"bbox": list(orig_bbox)}))
        else:
            remapped.append(cell)
    return remapped


def _extract_preprocessed_page(
    *,
    doc_ref: SourceDocumentRef,
    prepared: PreparedPage,
    extractor: PageExtractor,
    model_id: str,
    stage_version: str,
    prep_hash: str | None,
    options: Stage1PreprocessingOptions,
) -> PageArtifact:
    with Image.open(prepared.image_path) as raw_img:
        orig_rgb = raw_img.convert("RGB")
        orig_w, orig_h = orig_rgb.size
        if options.enable_image_enhancement:
            processed = preprocess_page_image(orig_rgb, config=options.enhancement)
        else:
            identity_tx = PageCoordinateTransform.identity(orig_w, orig_h)
            processed = ProcessedPageImage(
                image=orig_rgb,
                metadata=PagePreprocessingMetadata(
                    enhancement_enabled=False,
                    coordinate_transform=identity_tx,
                ),
                transform=identity_tx,
            )

    if options.enable_table_region_crop:
        detected_regions = detect_table_regions(
            processed.image,
            transform=processed.transform,
            config=options.layout,
        )
        merged_tables: list[TableGrid] = []
        seen_table_ids: set[str] = set()
        context_parts: list[str] = []
        seen_context: set[str] = set()
        resolved_model_id = model_id

        for detected in detected_regions:
            reg_artifact = extractor.extract_page(
                document_key=doc_ref.document_key,
                document_hash=doc_ref.document_hash,
                image=detected.encoded,
                page_index=prepared.page_index,
                render_dpi=prepared.dpi,
            )
            if reg_artifact.model_id:
                resolved_model_id = reg_artifact.model_id
            ctx_line = reg_artifact.page_context_text.strip()
            if ctx_line and ctx_line not in seen_context:
                seen_context.add(ctx_line)
                context_parts.append(ctx_line)

            for table in reg_artifact.tables:
                unique_id = table.table_id
                if unique_id in seen_table_ids:
                    unique_id = f"{detected.region.region_id}_{table.table_id}"
                seen_table_ids.add(unique_id)
                mapped_cells = _remap_cells_with_transform(
                    table.cells,
                    processed.transform,
                    region=detected.region,
                )
                merged_tables.append(
                    table.model_copy(
                        update={
                            "table_id": unique_id,
                            "cells": mapped_cells,
                            "region_id": detected.region.region_id,
                            "region_bbox": list(detected.region.original_page_bbox),
                        }
                    )
                )

        return PageArtifact(
            document_key=doc_ref.document_key,
            document_hash=doc_ref.document_hash,
            page_index=prepared.page_index,
            page_context_text="\n".join(context_parts),
            tables=merged_tables,
            stage=extractor.stage,
            stage_version=stage_version,
            model_id=resolved_model_id,
            prompt_hash=extractor.prompt_hash,
            render_dpi=prepared.dpi,
            preprocessing_hash=prep_hash,
            preprocessing=processed.metadata,
            table_regions=[d.region for d in detected_regions],
        )

    encoded_proc = encode_pil_image(processed.image)
    raw_artifact = extractor.extract_page(
        document_key=doc_ref.document_key,
        document_hash=doc_ref.document_hash,
        image=encoded_proc,
        page_index=prepared.page_index,
        render_dpi=prepared.dpi,
    )
    mapped_tables = [
        table.model_copy(
            update={
                "cells": _remap_cells_with_transform(table.cells, processed.transform),
            }
        )
        for table in raw_artifact.tables
    ]
    return raw_artifact.model_copy(
        update={
            "tables": mapped_tables,
            "stage_version": stage_version,
            "preprocessing_hash": prep_hash,
            "preprocessing": processed.metadata,
            "table_regions": [],
        }
    )


def _extract_or_load_page(
    *,
    doc_ref: SourceDocumentRef,
    prepared: PreparedPage,
    cache: PageArtifactCache,
    extractor: PageExtractor,
    model_id: str,
    cache_only: bool = False,
    preprocessing_options: Stage1PreprocessingOptions | None = None,
) -> PageArtifact:
    opts = preprocessing_options or Stage1PreprocessingOptions()
    stage_version = opts.effective_stage_version(extractor.stage_version)
    prep_hash = opts.cache_fingerprint()
    key = CacheKey(
        document_hash=doc_ref.document_hash,
        stage=extractor.stage,
        stage_version=stage_version,
        model_id=model_id,
        prompt_hash=extractor.prompt_hash,
        page_index=prepared.page_index,
        render_dpi=prepared.dpi,
        preprocessing_hash=prep_hash,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached
    if cache_only:
        raise Stage1CacheMissError(
            f"Missing cached Stage 1 PageArtifact for {doc_ref.document_key} "
            f"p{prepared.page_index} (model={model_id}, stage_version={stage_version})"
        )

    if opts.is_enabled:
        artifact = _extract_preprocessed_page(
            doc_ref=doc_ref,
            prepared=prepared,
            extractor=extractor,
            model_id=model_id,
            stage_version=stage_version,
            prep_hash=prep_hash,
            options=opts,
        )
    else:
        encoded = encode_prepared_page(prepared)
        artifact = extractor.extract_page(
            document_key=doc_ref.document_key,
            document_hash=doc_ref.document_hash,
            image=encoded,
            page_index=prepared.page_index,
            render_dpi=prepared.dpi,
        )
    cache.put(key, artifact)
    return artifact


def extract_document(
    *,
    doc_ref: SourceDocumentRef,
    gateway: ModelGateway,
    cache: PageArtifactCache,
    questions: Sequence[Question] = (),
    page_store: OriginalPageStore | None = None,
    extractor: PageExtractor | None = None,
    pdf_render_dpi: int = 300,
    pdf_triage_page_threshold: int = 8,
    pdf_triage_thumbnail_dpi: int = 72,
    cache_only: bool = False,
    preprocessing_options: Stage1PreprocessingOptions | None = None,
) -> DocumentExtractionResult:
    """Extract and atomically cache page-level PageArtifacts for image or PDF Source Documents."""
    active_store = page_store or OriginalPageStore(cache.cache_dir)
    active_extractor = extractor
    if active_extractor is None:
        active_extractor = (
            OcrVlmPageExtractor(gateway)
            if gateway.extraction_strategy == ExtractionStrategy.OCR_VLM
            else VisionPageExtractor(gateway)
        )
    model_id = gateway.model_for_role(ModelRole.VISION_EXTRACT)

    if doc_ref.media_type in SUPPORTED_IMAGE_MEDIA_TYPES:
        prepared = active_store.preserve_image_document(doc_ref)
        artifact = _extract_or_load_page(
            doc_ref=doc_ref,
            prepared=prepared,
            cache=cache,
            extractor=active_extractor,
            model_id=model_id,
            cache_only=cache_only,
            preprocessing_options=preprocessing_options,
        )
        return DocumentExtractionResult(
            document_key=doc_ref.document_key,
            page_count=1,
            triage_mode=TriageMode.SINGLE_IMAGE,
            artifacts=(artifact,),
            preserved_pages=(prepared,),
            candidate_pages=(0,),
        )

    if doc_ref.media_type != PDF_MEDIA_TYPE:
        raise ValueError(
            f"Unsupported Source Document media_type {doc_ref.media_type!r} "
            f"for {doc_ref.document_key}"
        )

    inspection = inspect_pdf(doc_ref.source_path)
    if inspection.page_count <= pdf_triage_page_threshold:
        triage_mode = TriageMode.SHORT_DOCUMENT
        selected_pages = tuple(range(inspection.page_count))
    else:
        try:
            triage = triage_long_pdf(
                doc_ref=doc_ref,
                inspection=inspection,
                questions=questions,
                gateway=gateway,
                page_store=active_store,
                thumbnail_dpi=pdf_triage_thumbnail_dpi,
                cache_dir=cache.cache_dir,
                cache_only=cache_only,
            )
        except TriageCacheMissError as exc:
            raise Stage1CacheMissError(str(exc)) from exc
        triage_mode = triage.mode
        selected_pages = tuple(sorted(set(triage.candidate_pages)))

    artifacts: list[PageArtifact] = []
    preserved_pages: list[PreparedPage] = []
    for page_index in selected_pages:
        prepared = active_store.render_pdf_page(doc_ref, page_index, dpi=pdf_render_dpi)
        preserved_pages.append(prepared)
        artifacts.append(
            _extract_or_load_page(
                doc_ref=doc_ref,
                prepared=prepared,
                cache=cache,
                extractor=active_extractor,
                model_id=model_id,
                cache_only=cache_only,
                preprocessing_options=preprocessing_options,
            )
        )

    return DocumentExtractionResult(
        document_key=doc_ref.document_key,
        page_count=inspection.page_count,
        triage_mode=triage_mode,
        artifacts=tuple(artifacts),
        preserved_pages=tuple(preserved_pages),
        candidate_pages=selected_pages,
    )


def extract_image_document(
    *,
    doc_ref: SourceDocumentRef,
    gateway: ModelGateway,
    cache: PageArtifactCache,
    extractor: PageExtractor | None = None,
    preprocessing_options: Stage1PreprocessingOptions | None = None,
) -> PageArtifact:
    """Extract and atomically cache PageArtifact for a single-image Source Document."""
    if doc_ref.media_type == PDF_MEDIA_TYPE:
        raise NotImplementedError(
            f"PDF Source Document {doc_ref.document_key} requires extract_document."
        )
    result = extract_document(
        doc_ref=doc_ref,
        gateway=gateway,
        cache=cache,
        extractor=extractor,
        preprocessing_options=preprocessing_options,
    )
    return result.artifacts[0]
