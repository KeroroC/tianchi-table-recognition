"""Tests for three-layer configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from tianchi_table_recognition.config import CLIOverrides, load_config
from tianchi_table_recognition.models import ModelRole


def test_load_config_reads_repo_defaults() -> None:
    cfg = load_config(env={}, cli_overrides=None)

    assert cfg.bailian_base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert cfg.model_roles[ModelRole.VISION_EXTRACT] == "qwen-vl-max"
    assert cfg.model_roles[ModelRole.VISION_VERIFY] == "qwen-vl-max"
    assert cfg.model_roles[ModelRole.VISION_TRIAGE] == "qwen-vl-plus"
    assert cfg.model_roles[ModelRole.TEXT_REASON] == "qwen-max"
    assert cfg.work_dir == Path("work")
    assert cfg.api_key is None
    assert cfg.pdf_render_dpi == 300
    assert cfg.pdf_triage_page_threshold == 8
    assert cfg.pdf_triage_thumbnail_dpi == 72
    assert cfg.max_concurrency == 4
    assert cfg.max_retries == 3
    assert cfg.retry_base_delay_seconds == 0.5
    assert cfg.retry_max_delay_seconds == 16.0
    assert cfg.max_cost_cny is None
    assert cfg.max_calls is None
    assert cfg.enable_image_enhancement is False
    assert cfg.enable_table_region_crop is False
    assert cfg.low_res_min_edge == 900
    assert cfg.low_res_max_edge == 1400
    assert cfg.low_res_upscale_factor == 2
    assert cfg.clahe_clip_limit == 2.0
    assert cfg.clahe_tile_grid_size == 8
    assert cfg.table_region_margin_px == 12
    assert cfg.enable_local_rerecognition is False
    assert cfg.local_rerecognition_max_attempts == 2
    assert cfg.local_rerecognition_margin_px == 8
    assert cfg.local_rerecognition_max_cells_per_round == 3


def test_env_overrides_repo_defaults(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "ext_dataset"
    work_dir = tmp_path / "local_work"
    env = {
        "TTR_DATASET_DIR": str(dataset_dir),
        "TTR_QUESTIONS_FILE": "custom_questions.xlsx",
        "TTR_TEMPLATE_FILE": "custom_template.xlsx",
        "TTR_DOCUMENTS_DIR": "docs",
        "TTR_WORK_DIR": str(work_dir),
        "TTR_BAILIAN_BASE_URL": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "TTR_MODEL_VISION_EXTRACT": "qwen2.5-vl-72b-instruct",
        "TTR_MODEL_TEXT_REASON": "qwen-plus",
        "DASHSCOPE_API_KEY": "sk-test-env-key",
        "TTR_PDF_RENDER_DPI": "240",
        "TTR_PDF_TRIAGE_PAGE_THRESHOLD": "12",
        "TTR_PDF_TRIAGE_THUMBNAIL_DPI": "96",
        "TTR_MAX_CONCURRENCY": "8",
        "TTR_MAX_RETRIES": "5",
        "TTR_RETRY_BASE_DELAY_SECONDS": "1.25",
        "TTR_RETRY_MAX_DELAY_SECONDS": "30.0",
        "TTR_MAX_COST_CNY": "12.5",
        "TTR_MAX_CALLS": "200",
    }

    cfg = load_config(env=env)

    assert cfg.dataset_dir == dataset_dir
    assert cfg.questions_path == dataset_dir / "custom_questions.xlsx"
    assert cfg.submission_template_path == dataset_dir / "custom_template.xlsx"
    assert cfg.documents_dir_path == dataset_dir / "docs"
    assert cfg.work_dir == work_dir
    assert cfg.bailian_base_url == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    assert cfg.model_roles[ModelRole.VISION_EXTRACT] == "qwen2.5-vl-72b-instruct"
    assert cfg.model_roles[ModelRole.TEXT_REASON] == "qwen-plus"
    assert cfg.api_key == "sk-test-env-key"
    assert cfg.pdf_render_dpi == 240
    assert cfg.pdf_triage_page_threshold == 12
    assert cfg.pdf_triage_thumbnail_dpi == 96
    assert cfg.max_concurrency == 8
    assert cfg.max_retries == 5
    assert cfg.retry_base_delay_seconds == 1.25
    assert cfg.retry_max_delay_seconds == 30.0
    assert cfg.max_cost_cny == 12.5
    assert cfg.max_calls == 200


def test_cli_overrides_env_without_clobbering_unset_fields(tmp_path: Path) -> None:
    env_dataset = tmp_path / "env_data"
    cli_work = tmp_path / "cli_work"
    abs_questions = tmp_path / "abs_questions.xlsx"
    env = {
        "TTR_DATASET_DIR": str(env_dataset),
        "TTR_WORK_DIR": str(tmp_path / "env_work"),
        "TTR_MODEL_VISION_EXTRACT": "qwen-vl-plus",
        "TTR_PDF_RENDER_DPI": "240",
        "TTR_PDF_TRIAGE_PAGE_THRESHOLD": "10",
        "TTR_MAX_CONCURRENCY": "6",
        "TTR_MAX_RETRIES": "4",
        "TTR_MAX_COST_CNY": "15.0",
        "TTR_MAX_CALLS": "100",
    }
    overrides = CLIOverrides(
        work_dir=cli_work,
        questions_file=abs_questions,
        vision_extract_model=None,
        pdf_render_dpi=300,
        pdf_triage_page_threshold=5,
        max_concurrency=2,
        max_retries=None,
        retry_base_delay_seconds=0.25,
        retry_max_delay_seconds=4.0,
        max_cost_cny=None,
        max_calls=50,
    )

    cfg = load_config(env=env, cli_overrides=overrides)

    assert cfg.dataset_dir == env_dataset
    assert cfg.work_dir == cli_work
    assert cfg.questions_path == abs_questions
    assert cfg.model_roles[ModelRole.VISION_EXTRACT] == "qwen-vl-plus"
    assert cfg.pdf_render_dpi == 300
    assert cfg.pdf_triage_page_threshold == 5
    assert cfg.max_concurrency == 2
    assert cfg.max_retries == 4
    assert cfg.retry_base_delay_seconds == 0.25
    assert cfg.retry_max_delay_seconds == 4.0
    assert cfg.max_cost_cny == 15.0
    assert cfg.max_calls == 50


def test_layer1_and_layer2_env_and_cli_overrides() -> None:
    env = {
        "TTR_ENABLE_IMAGE_ENHANCEMENT": "true",
        "TTR_ENABLE_TABLE_REGION_CROP": "0",
        "TTR_LOW_RES_MIN_EDGE": "800",
        "TTR_LOW_RES_MAX_EDGE": "1200",
        "TTR_LOW_RES_UPSCALE_FACTOR": "3",
        "TTR_CLAHE_CLIP_LIMIT": "2.5",
        "TTR_CLAHE_TILE_GRID_SIZE": "6",
        "TTR_TABLE_REGION_MARGIN_PX": "16",
    }
    cfg_env = load_config(env=env)
    assert cfg_env.enable_image_enhancement is True
    assert cfg_env.enable_table_region_crop is False
    assert cfg_env.low_res_min_edge == 800
    assert cfg_env.low_res_max_edge == 1200
    assert cfg_env.low_res_upscale_factor == 3
    assert cfg_env.clahe_clip_limit == 2.5
    assert cfg_env.clahe_tile_grid_size == 6
    assert cfg_env.table_region_margin_px == 16

    cfg_cli = load_config(
        env=env,
        cli_overrides=CLIOverrides(
            enable_image_enhancement=False,
            enable_table_region_crop=True,
            table_region_margin_px=20,
        ),
    )
    assert cfg_cli.enable_image_enhancement is False
    assert cfg_cli.enable_table_region_crop is True
    assert cfg_cli.table_region_margin_px == 20

    with pytest.raises(ValueError, match="TTR_ENABLE_IMAGE_ENHANCEMENT"):
        load_config(env={"TTR_ENABLE_IMAGE_ENHANCEMENT": "maybe"})


def test_layer4_local_rerecognition_env_and_cli_overrides() -> None:
    env = {
        "TTR_ENABLE_LOCAL_RERECOGNITION": "true",
        "TTR_LOCAL_RERECOGNITION_MAX_ATTEMPTS": "3",
        "TTR_LOCAL_RERECOGNITION_MARGIN_PX": "12",
        "TTR_LOCAL_RERECOGNITION_MAX_CELLS_PER_ROUND": "4",
    }
    cfg_env = load_config(env=env)
    assert cfg_env.enable_local_rerecognition is True
    assert cfg_env.local_rerecognition_max_attempts == 3
    assert cfg_env.local_rerecognition_margin_px == 12
    assert cfg_env.local_rerecognition_max_cells_per_round == 4

    cfg_cli = load_config(
        env=env,
        cli_overrides=CLIOverrides(
            enable_local_rerecognition=False,
            local_rerecognition_max_attempts=1,
            local_rerecognition_margin_px=4,
            local_rerecognition_max_cells_per_round=2,
        ),
    )
    assert cfg_cli.enable_local_rerecognition is False
    assert cfg_cli.local_rerecognition_max_attempts == 1
    assert cfg_cli.local_rerecognition_margin_px == 4
    assert cfg_cli.local_rerecognition_max_cells_per_round == 2

    with pytest.raises(ValueError, match="TTR_ENABLE_LOCAL_RERECOGNITION"):
        load_config(env={"TTR_ENABLE_LOCAL_RERECOGNITION": "invalid"})

