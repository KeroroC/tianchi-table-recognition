"""Compare both extraction strategies through the CLI over one shared page cache."""

import json
from pathlib import Path

import pytest

from tests.fakes import FakeModelTransport
from tests.fixtures_factory import (
    SyntheticQuestionRow,
    create_synthetic_image,
    create_synthetic_table_page,
    write_questions_workbook,
)
from tianchi_table_recognition.cli import EXIT_OK, main
from tianchi_table_recognition.config import load_config
from tianchi_table_recognition.gateway import (
    BudgetExceededError,
    ModelGateway,
    TransientTransportError,
    TransportRequest,
    TransportResponse,
)
from tianchi_table_recognition.models import ModelRole, SourceDocumentRef
from tianchi_table_recognition.stage1 import (
    PageArtifactCache,
    Stage1CacheMissError,
    extract_document,
)


def test_switch_strategies_compare_and_replay_cropped_page(tmp_path: Path) -> None:
    create_synthetic_table_page(tmp_path / "docs" / "private.png")
    write_questions_workbook(
        tmp_path / "tests.xlsx",
        [
            SyntheticQuestionRow("q1", "private.png", "extract", "编号？", None, "string"),
        ],
    )
    work = tmp_path / "work"
    bbox = [10, 20, 200, 250]

    def handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            content = json.dumps(
                {
                    "tables": [
                        {
                            "table_id": "t",
                            "row_count": 1,
                            "col_count": 2,
                            "cells": [
                                {"row": 0, "col": 0, "colspan": 2, "bbox": bbox, "text": "7"}
                            ],
                        }
                    ]
                }
            )
        elif req.model_role == ModelRole.OCR:
            content = '{"words_info":[{"text":"007","rotate_rect":[30,30,20,8,0]}]}'
        else:
            content = json.loads(req.user_prompt.split("TablesJSON: ")[1])[0]["cells"][0]["text"]
        return TransportResponse(
            content=content, prompt_tokens=10, completion_tokens=5, total_tokens=15
        )

    fake = FakeModelTransport(handler=handler)
    args = [
        "run",
        "--dataset-dir",
        str(tmp_path),
        "--documents-dir",
        "docs",
        "--work-dir",
        str(work),
        "--table-region-crop",
        "--no-export",
    ]
    for run_id, strategy in [("base", "vlm"), ("ocr", "ocr_vlm"), ("warm", "ocr_vlm")]:
        assert (
            main([*args, "--run-id", run_id, "--extraction-strategy", strategy], transport=fake)
            == EXIT_OK
        )
    assert fake.count_calls(ModelRole.VISION_EXTRACT) == 2
    ocr_requests = [r for r in fake.requests if r.model_role == ModelRole.OCR]
    assert len(ocr_requests) == 1
    (ocr_image,) = ocr_requests[0].images
    assert ocr_image.width < 1200
    assert ocr_image == next(
        r.images[0] for r in fake.requests if r.model_role == ModelRole.VISION_EXTRACT
    )
    fake.assert_no_filename_leak(["private.png"])

    artifacts = [json.loads(p.read_text()) for p in (work / "cache/page_artifacts").glob("*.json")]
    assert len(artifacts) == 2
    localized = next(a for a in artifacts if a["tables"][0]["cells"][0]["text"] == "007")
    cell = localized["tables"][0]["cells"][0]
    x, y, *_ = localized["tables"][0]["region_bbox"]
    assert x > 0 and y > 0
    assert cell["bbox"] == pytest.approx(
        [
            x + 0.01 * ocr_image.width,
            y + 0.02 * ocr_image.height,
            x + 0.2 * ocr_image.width,
            y + 0.25 * ocr_image.height,
        ]
    )
    assert cell["colspan"] == 2

    comparison = tmp_path / "diff.json"
    assert (
        main(
            [
                "compare",
                "base",
                "ocr",
                "--work-dir",
                str(work),
                "--format",
                "json",
                "--output",
                str(comparison),
            ]
        )
        == EXIT_OK
    )
    diff = json.loads(comparison.read_text())
    assert diff["by_model_role"]["ocr"]["calls"]["delta"] == 1
    assert [(d["answer_a"], d["answer_b"]) for d in diff["diffs"]] == [("7", "007")]


def test_failed_ocr_obeys_shared_budget_and_only_complete_results_are_cached(
    tmp_path: Path,
) -> None:
    path = tmp_path / "private.png"
    create_synthetic_image(path)
    doc = SourceDocumentRef(
        document_key="doc_1",
        document_hash="a" * 64,
        source_path=path,
        file_name=path.name,
        media_type="image/png",
    )
    cache = PageArtifactCache(tmp_path)
    fail_ocr = True

    def handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.OCR:
            if fail_ocr:
                raise TransientTransportError("rate limited", status_code=429)
            return TransportResponse(content='{"words_info": []}')
        return TransportResponse(
            content='{"tables":[{"table_id":"t","row_count":1,"col_count":1}]}'
        )

    fake = FakeModelTransport(handler=handler)
    env = {"TTR_EXTRACTION_STRATEGY": "ocr_vlm", "TTR_RETRY_BASE_DELAY_SECONDS": "0"}

    def gateway(run: str, **overrides: str) -> ModelGateway:
        return ModelGateway(load_config(env=env | overrides), fake, run, tmp_path / f"{run}.jsonl")

    capped = gateway("capped", TTR_MAX_CALLS="3")
    with pytest.raises(BudgetExceededError):
        extract_document(doc_ref=doc, gateway=capped, cache=cache)
    ledger = [json.loads(line) for line in capped.ledger_path.read_text().splitlines()]
    assert [(r["model_role"], r["status"], r["attempt"]) for r in ledger] == [
        ("vision_extract", "ok", 1),
        ("ocr", "error", 1),
        ("ocr", "error", 2),
    ]
    assert all(r["endpoint_host"] == "dashscope.aliyuncs.com" for r in ledger)
    resumed = gateway("resumed")
    with pytest.raises(Stage1CacheMissError):
        extract_document(doc_ref=doc, gateway=resumed, cache=cache, cache_only=True)
    fail_ocr = False
    result = extract_document(doc_ref=doc, gateway=resumed, cache=cache)
    assert extract_document(doc_ref=doc, gateway=resumed, cache=cache, cache_only=True) == result
    changed = gateway("changed", TTR_MODEL_OCR="qwen-vl-ocr-2025-11-20")
    with pytest.raises(Stage1CacheMissError):
        extract_document(doc_ref=doc, gateway=changed, cache=cache, cache_only=True)
    assert changed.calls_used == 0
