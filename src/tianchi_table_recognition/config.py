"""Three-layer configuration loader (repo defaults -> env vars -> CLI overrides)."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tianchi_table_recognition.models import (
    ExtractionStrategy,
    ModelRole,
    VerificationMode,
    VoteFallback,
)

_PACKAGED_DEFAULTS = Path(__file__).with_name("default.toml")
_SOURCE_DEFAULTS = Path(__file__).resolve().parents[2] / "config" / "default.toml"


class PricingRate(BaseModel):
    """Token pricing rates in CNY per 1,000 tokens."""

    model_config = ConfigDict(frozen=True)

    input: float = Field(ge=0.0)
    output: float = Field(ge=0.0)


class CLIOverrides(BaseModel):
    """Optional CLI-level overrides; None values preserve lower-precedence layers."""

    model_config = ConfigDict(frozen=True)

    dataset_dir: Path | None = None
    questions_file: Path | None = None
    submission_template_file: Path | None = None
    documents_dir: Path | None = None
    work_dir: Path | None = None
    bailian_base_url: str | None = None
    vision_extract_model: str | None = None
    extraction_strategy: ExtractionStrategy | None = None
    text_reason_model: str | None = None
    pdf_render_dpi: int | None = None
    pdf_triage_page_threshold: int | None = None
    max_concurrency: int | None = None
    max_retries: int | None = None
    retry_base_delay_seconds: float | None = None
    retry_max_delay_seconds: float | None = None
    max_cost_cny: float | None = None
    max_calls: int | None = None
    vote_fallback: VoteFallback | None = None
    verification_mode: VerificationMode | None = None
    enable_image_enhancement: bool | None = None
    enable_table_region_crop: bool | None = None
    low_res_min_edge: int | None = None
    low_res_max_edge: int | None = None
    low_res_upscale_factor: int | None = None
    clahe_clip_limit: float | None = None
    clahe_tile_grid_size: int | None = None
    table_region_margin_px: int | None = None
    enable_local_rerecognition: bool | None = None
    local_rerecognition_max_attempts: int | None = None
    local_rerecognition_margin_px: int | None = None
    local_rerecognition_max_cells_per_round: int | None = None


class AppConfig(BaseModel):
    """Resolved runtime configuration for the pipeline."""

    model_config = ConfigDict(frozen=True)

    bailian_base_url: str
    work_dir: Path
    dataset_dir: Path | None
    questions_file: Path
    submission_template_file: Path
    documents_dir: Path
    model_roles: dict[ModelRole, str]
    pricing_cny_per_1k_tokens: dict[str, PricingRate]
    api_key: str | None = None
    extraction_strategy: ExtractionStrategy = ExtractionStrategy.VLM
    pdf_render_dpi: int = Field(default=300, ge=72)
    pdf_triage_page_threshold: int = Field(default=8, ge=1)
    pdf_triage_thumbnail_dpi: int = Field(default=72, ge=36)
    max_concurrency: int = Field(default=4, ge=1)
    max_retries: int = Field(default=3, ge=0)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0.0)
    retry_max_delay_seconds: float = Field(default=16.0, ge=0.0)
    max_cost_cny: float | None = Field(default=None, ge=0.0)
    max_calls: int | None = Field(default=None, ge=0)
    vote_fallback: VoteFallback = VoteFallback.PRIMARY
    verification_mode: VerificationMode = VerificationMode.OFF
    enable_image_enhancement: bool = False
    enable_table_region_crop: bool = False
    low_res_min_edge: int = Field(default=900, ge=64)
    low_res_max_edge: int = Field(default=1400, ge=64)
    low_res_upscale_factor: int = Field(default=2, ge=1, le=4)
    clahe_clip_limit: float = Field(default=2.0, gt=0.0)
    clahe_tile_grid_size: int = Field(default=8, ge=2, le=32)
    table_region_margin_px: int = Field(default=12, ge=0, le=128)
    # None verifies subtotal mismatches. True also enables answer-based Layer 4 triggers.
    enable_local_rerecognition: bool | None = None
    local_rerecognition_max_attempts: int = Field(default=2, ge=1, le=5)
    local_rerecognition_margin_px: int = Field(default=8, ge=0, le=128)
    local_rerecognition_max_cells_per_round: int = Field(default=3, ge=1, le=10)

    def resolve_dataset_path(self, raw_path: Path) -> Path:
        """Resolve a relative dataset path against dataset_dir if configured."""
        if raw_path.is_absolute() or self.dataset_dir is None:
            return raw_path
        return self.dataset_dir / raw_path

    @property
    def questions_path(self) -> Path:
        """Resolved path to the competition questions spreadsheet."""
        return self.resolve_dataset_path(self.questions_file)

    @property
    def submission_template_path(self) -> Path:
        """Resolved path to the competition submission template spreadsheet."""
        return self.resolve_dataset_path(self.submission_template_file)

    @property
    def documents_dir_path(self) -> Path:
        """Resolved directory containing Source Documents."""
        return self.resolve_dataset_path(self.documents_dir)

    def model_for_role(self, role: ModelRole) -> str:
        """Return configured model ID for a logical Model Role."""
        return self.model_roles[role]

    def pricing_for_model(self, model_id: str) -> PricingRate:
        """Return token pricing for model_id, falling back to 'default'."""
        return self.pricing_cny_per_1k_tokens.get(
            model_id,
            self.pricing_cny_per_1k_tokens.get("default", PricingRate(input=0.0, output=0.0)),
        )


def _load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _parse_bool_env(raw: str, env_key: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value {raw!r} for environment variable {env_key}.")


def _apply_env(
    values: dict[str, Any],
    model_roles: dict[ModelRole, str],
    env_map: Mapping[str, str],
) -> None:
    str_keys = {
        "TTR_EXTRACTION_STRATEGY": "extraction_strategy",
        "TTR_VOTE_FALLBACK": "vote_fallback",
        "TTR_VERIFICATION_MODE": "verification_mode",
        "TTR_BAILIAN_BASE_URL": "bailian_base_url",
        "TTR_WORK_DIR": "work_dir",
        "TTR_DATASET_DIR": "dataset_dir",
        "TTR_QUESTIONS_FILE": "questions_file",
        "TTR_TEMPLATE_FILE": "submission_template_file",
        "TTR_DOCUMENTS_DIR": "documents_dir",
        "DASHSCOPE_API_KEY": "api_key",
    }
    for env_key, target_key in str_keys.items():
        if raw := env_map.get(env_key):
            values[target_key] = raw

    role_env_keys = {
        ModelRole.OCR: "TTR_MODEL_OCR",
        ModelRole.VISION_EXTRACT: "TTR_MODEL_VISION_EXTRACT",
        ModelRole.VISION_VERIFY: "TTR_MODEL_VISION_VERIFY",
        ModelRole.VISION_TRIAGE: "TTR_MODEL_VISION_TRIAGE",
        ModelRole.TEXT_REASON: "TTR_MODEL_TEXT_REASON",
    }
    for role, env_key in role_env_keys.items():
        if raw := env_map.get(env_key):
            model_roles[role] = raw

    int_keys = {
        "TTR_PDF_RENDER_DPI": "pdf_render_dpi",
        "TTR_PDF_TRIAGE_PAGE_THRESHOLD": "pdf_triage_page_threshold",
        "TTR_PDF_TRIAGE_THUMBNAIL_DPI": "pdf_triage_thumbnail_dpi",
        "TTR_MAX_CONCURRENCY": "max_concurrency",
        "TTR_MAX_RETRIES": "max_retries",
        "TTR_MAX_CALLS": "max_calls",
        "TTR_LOW_RES_MIN_EDGE": "low_res_min_edge",
        "TTR_LOW_RES_MAX_EDGE": "low_res_max_edge",
        "TTR_LOW_RES_UPSCALE_FACTOR": "low_res_upscale_factor",
        "TTR_CLAHE_TILE_GRID_SIZE": "clahe_tile_grid_size",
        "TTR_TABLE_REGION_MARGIN_PX": "table_region_margin_px",
        "TTR_LOCAL_RERECOGNITION_MAX_ATTEMPTS": "local_rerecognition_max_attempts",
        "TTR_LOCAL_RERECOGNITION_MARGIN_PX": "local_rerecognition_margin_px",
        "TTR_LOCAL_RERECOGNITION_MAX_CELLS_PER_ROUND": "local_rerecognition_max_cells_per_round",
    }
    for env_key, target_key in int_keys.items():
        if raw := env_map.get(env_key):
            values[target_key] = int(raw)

    float_keys = {
        "TTR_RETRY_BASE_DELAY_SECONDS": "retry_base_delay_seconds",
        "TTR_RETRY_MAX_DELAY_SECONDS": "retry_max_delay_seconds",
        "TTR_MAX_COST_CNY": "max_cost_cny",
        "TTR_CLAHE_CLIP_LIMIT": "clahe_clip_limit",
    }
    for env_key, target_key in float_keys.items():
        if raw := env_map.get(env_key):
            values[target_key] = float(raw)

    bool_keys = {
        "TTR_ENABLE_IMAGE_ENHANCEMENT": "enable_image_enhancement",
        "TTR_ENABLE_TABLE_REGION_CROP": "enable_table_region_crop",
        "TTR_ENABLE_LOCAL_RERECOGNITION": "enable_local_rerecognition",
    }
    for env_key, target_key in bool_keys.items():
        if env_key in env_map and env_map[env_key].strip() != "":
            values[target_key] = _parse_bool_env(env_map[env_key], env_key)


def _apply_cli(
    values: dict[str, Any],
    model_roles: dict[ModelRole, str],
    cli: CLIOverrides,
) -> None:
    cli_map: list[tuple[str, Any]] = [
        ("extraction_strategy", cli.extraction_strategy),
        ("vote_fallback", cli.vote_fallback),
        ("verification_mode", cli.verification_mode),
        ("bailian_base_url", cli.bailian_base_url),
        ("work_dir", cli.work_dir),
        ("dataset_dir", cli.dataset_dir),
        ("questions_file", cli.questions_file),
        ("submission_template_file", cli.submission_template_file),
        ("documents_dir", cli.documents_dir),
        ("pdf_render_dpi", cli.pdf_render_dpi),
        ("pdf_triage_page_threshold", cli.pdf_triage_page_threshold),
        ("max_concurrency", cli.max_concurrency),
        ("max_retries", cli.max_retries),
        ("retry_base_delay_seconds", cli.retry_base_delay_seconds),
        ("retry_max_delay_seconds", cli.retry_max_delay_seconds),
        ("max_cost_cny", cli.max_cost_cny),
        ("max_calls", cli.max_calls),
        ("enable_image_enhancement", cli.enable_image_enhancement),
        ("enable_table_region_crop", cli.enable_table_region_crop),
        ("low_res_min_edge", cli.low_res_min_edge),
        ("low_res_max_edge", cli.low_res_max_edge),
        ("low_res_upscale_factor", cli.low_res_upscale_factor),
        ("clahe_clip_limit", cli.clahe_clip_limit),
        ("clahe_tile_grid_size", cli.clahe_tile_grid_size),
        ("table_region_margin_px", cli.table_region_margin_px),
        ("enable_local_rerecognition", cli.enable_local_rerecognition),
        ("local_rerecognition_max_attempts", cli.local_rerecognition_max_attempts),
        ("local_rerecognition_margin_px", cli.local_rerecognition_margin_px),
        ("local_rerecognition_max_cells_per_round", cli.local_rerecognition_max_cells_per_round),
    ]
    for target_key, val in cli_map:
        if val is not None:
            values[target_key] = val

    role_cli_map = {
        ModelRole.VISION_EXTRACT: cli.vision_extract_model,
        ModelRole.TEXT_REASON: cli.text_reason_model,
    }
    for role, val in role_cli_map.items():
        if val is not None:
            model_roles[role] = val


def load_config(
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    cli_overrides: CLIOverrides | None = None,
) -> AppConfig:
    """Load configuration merging repo defaults -> environment variables -> CLI overrides."""
    default_path = _PACKAGED_DEFAULTS if _PACKAGED_DEFAULTS.is_file() else _SOURCE_DEFAULTS
    raw = _load_toml(config_path or default_path)

    values: dict[str, Any] = {
        "extraction_strategy": raw.get("extraction_strategy", ExtractionStrategy.VLM),
        "vote_fallback": raw.get("vote_fallback", "primary"),
        "verification_mode": raw.get("verification_mode", "off"),
        "bailian_base_url": raw["bailian_base_url"],
        "work_dir": raw["work_dir"],
        "dataset_dir": raw.get("dataset_dir") or None,
        "questions_file": raw["questions_file"],
        "submission_template_file": raw["submission_template_file"],
        "documents_dir": raw["documents_dir"],
        "pdf_render_dpi": raw.get("pdf_render_dpi", 300),
        "pdf_triage_page_threshold": raw.get("pdf_triage_page_threshold", 8),
        "pdf_triage_thumbnail_dpi": raw.get("pdf_triage_thumbnail_dpi", 72),
        "max_concurrency": raw.get("max_concurrency", 4),
        "max_retries": raw.get("max_retries", 3),
        "retry_base_delay_seconds": raw.get("retry_base_delay_seconds", 0.5),
        "retry_max_delay_seconds": raw.get("retry_max_delay_seconds", 16.0),
        "max_cost_cny": raw.get("max_cost_cny"),
        "max_calls": raw.get("max_calls"),
        "api_key": None,
        "enable_image_enhancement": bool(raw.get("enable_image_enhancement", False)),
        "enable_table_region_crop": bool(raw.get("enable_table_region_crop", False)),
        "low_res_min_edge": raw.get("low_res_min_edge", 900),
        "low_res_max_edge": raw.get("low_res_max_edge", 1400),
        "low_res_upscale_factor": raw.get("low_res_upscale_factor", 2),
        "clahe_clip_limit": raw.get("clahe_clip_limit", 2.0),
        "clahe_tile_grid_size": raw.get("clahe_tile_grid_size", 8),
        "table_region_margin_px": raw.get("table_region_margin_px", 12),
        "enable_local_rerecognition": raw.get("enable_local_rerecognition"),
        "local_rerecognition_max_attempts": raw.get("local_rerecognition_max_attempts", 2),
        "local_rerecognition_margin_px": raw.get("local_rerecognition_margin_px", 8),
        "local_rerecognition_max_cells_per_round": raw.get(
            "local_rerecognition_max_cells_per_round", 3
        ),
    }

    # Older configurations predate the optional OCR role.
    raw_roles = dict(raw.get("model_roles", {}))
    raw_roles.setdefault(ModelRole.OCR.value, "qwen-vl-ocr")
    model_roles: dict[ModelRole, str] = {
        role: str(raw_roles[role.value]) for role in ModelRole
    }

    env_map = os.environ if env is None else env
    _apply_env(values, model_roles, env_map)

    if cli_overrides is not None:
        _apply_cli(values, model_roles, cli_overrides)

    raw_pricing = raw.get("pricing_cny_per_1k_tokens", {})
    pricing = {
        name: PricingRate.model_validate(rate) for name, rate in raw_pricing.items()
    }

    dataset_dir_raw = values["dataset_dir"]
    return AppConfig(
        extraction_strategy=ExtractionStrategy(values["extraction_strategy"]),
        vote_fallback=VoteFallback(values["vote_fallback"]),
        verification_mode=VerificationMode(values["verification_mode"]),
        bailian_base_url=str(values["bailian_base_url"]),
        work_dir=Path(values["work_dir"]),
        dataset_dir=Path(dataset_dir_raw) if dataset_dir_raw else None,
        questions_file=Path(values["questions_file"]),
        submission_template_file=Path(values["submission_template_file"]),
        documents_dir=Path(values["documents_dir"]),
        model_roles=model_roles,
        pricing_cny_per_1k_tokens=pricing,
        api_key=str(values["api_key"]) if values["api_key"] else None,
        pdf_render_dpi=int(values["pdf_render_dpi"]),
        pdf_triage_page_threshold=int(values["pdf_triage_page_threshold"]),
        pdf_triage_thumbnail_dpi=int(values["pdf_triage_thumbnail_dpi"]),
        max_concurrency=int(values["max_concurrency"]),
        max_retries=int(values["max_retries"]),
        retry_base_delay_seconds=float(values["retry_base_delay_seconds"]),
        retry_max_delay_seconds=float(values["retry_max_delay_seconds"]),
        max_cost_cny=float(values["max_cost_cny"]) if values["max_cost_cny"] is not None else None,
        max_calls=int(values["max_calls"]) if values["max_calls"] is not None else None,
        enable_image_enhancement=bool(values["enable_image_enhancement"]),
        enable_table_region_crop=bool(values["enable_table_region_crop"]),
        low_res_min_edge=int(values["low_res_min_edge"]),
        low_res_max_edge=int(values["low_res_max_edge"]),
        low_res_upscale_factor=int(values["low_res_upscale_factor"]),
        clahe_clip_limit=float(values["clahe_clip_limit"]),
        clahe_tile_grid_size=int(values["clahe_tile_grid_size"]),
        table_region_margin_px=int(values["table_region_margin_px"]),
        enable_local_rerecognition=values["enable_local_rerecognition"],
        local_rerecognition_max_attempts=int(values["local_rerecognition_max_attempts"]),
        local_rerecognition_margin_px=int(values["local_rerecognition_margin_px"]),
        local_rerecognition_max_cells_per_round=int(
            values["local_rerecognition_max_cells_per_round"]
        ),
    )
