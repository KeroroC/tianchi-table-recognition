"""Tests for bbox-driven 2x/4x original-image local re-recognition (Layer 4)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from tests.fakes import FakeModelTransport
from tests.fixtures_factory import (
    SyntheticQuestionRow,
    create_synthetic_image,
    synthetic_grid,
    write_questions_workbook,
    write_submission_template,
)
from tianchi_table_recognition.config import load_config
from tianchi_table_recognition.gateway import (
    BudgetExceededError,
    EncodedImage,
    ModelGateway,
    TransportRequest,
    TransportResponse,
)
from tianchi_table_recognition.models import (
    AnswerFormat,
    ModelRole,
    PageArtifact,
    Question,
    QuestionType,
    TableCell,
    TableGrid,
    VerificationMode,
)
from tianchi_table_recognition.pipeline import run_pipeline
from tianchi_table_recognition.preprocessing import PreparedPage
from tianchi_table_recognition.rerecognition import LocalRerecognizer, crop_cell_image
from tianchi_table_recognition.stage2 import Stage2Router

REVENUE_BBOX = [100.0, 100.0, 140.0, 120.0]


def _make_page(
    tmp_path: Path,
    *,
    width: int = 400,
    height: int = 300,
    red_rect: tuple[int, int, int, int] | None = None,
    doc_key: str = "doc_rr_001",
    page_index: int = 0,
) -> PreparedPage:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    if red_rect is not None:
        ImageDraw.Draw(img).rectangle(red_rect, fill=(255, 0, 0))
    path = tmp_path / f"{doc_key}_p{page_index}.png"
    img.save(path, format="PNG")
    return PreparedPage(
        document_key=doc_key,
        document_hash="c" * 64,
        page_index=page_index,
        image_path=path,
        width=width,
        height=height,
        dpi=300,
    )


def _decode(encoded: EncodedImage) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(encoded.data_base64))).convert("RGB")


def _make_gateway(
    tmp_path: Path,
    transport: FakeModelTransport,
    *,
    max_calls: int | None = None,
) -> ModelGateway:
    cfg = load_config(env={"TTR_WORK_DIR": str(tmp_path / "work")})
    return ModelGateway(
        config=cfg,
        transport=transport,
        run_id="rerecognition_test",
        ledger_path=tmp_path / "work" / "runs" / "rerecognition_test" / "audit.jsonl",
        max_calls=max_calls,
    )


def _revenue_artifact(
    *,
    revenue_text: str | None,
    revenue_uncertain: bool,
    revenue_bbox: list[float] | None = REVENUE_BBOX,
    doc_key: str = "doc_rr_001",
) -> PageArtifact:
    grid = TableGrid(
        table_id="t1",
        title="利润表",
        row_count=3,
        col_count=2,
        header_row_count=1,
        cells=[
            TableCell(row=0, col=0, text="项目", bbox=[20, 60, 100, 100]),
            TableCell(row=0, col=1, text="2023年", bbox=[100, 60, 140, 100]),
            TableCell(row=1, col=0, text="营业收入", bbox=[20, 100, 100, 120]),
            TableCell(
                row=1,
                col=1,
                text=revenue_text,
                bbox=revenue_bbox,
                uncertain=revenue_uncertain,
            ),
            TableCell(row=2, col=0, text="净利润", bbox=[20, 120, 100, 140]),
            TableCell(row=2, col=1, text="50", bbox=[100, 120, 140, 140]),
        ],
    )
    return PageArtifact(
        document_key=doc_key,
        document_hash="c" * 64,
        page_index=0,
        page_context_text="单位：元",
        tables=[grid],
        stage="stage1_page_extract",
        stage_version="1.0",
        model_id="qwen-vl-max",
        prompt_hash="p" * 16,
    )


def _revenue_question(
    qid: str = "q_rev",
    *,
    question_type: QuestionType = QuestionType.EXTRACT,
    answer_format: AnswerFormat = AnswerFormat.NUMBER,
    doc_key: str = "doc_rr_001",
) -> Question:
    return Question(
        id=qid,
        document_key=doc_key,
        question_type=question_type,
        question="2023年营业收入是多少元？",
        table_hint="利润表",
        answer_format=answer_format,
    )


def _grid_aware_handler(
    *,
    vision_texts: list[str],
    answer_when_seen: dict[str, str],
    default_answer: str = "无法确定",
) -> tuple[FakeModelTransport, list[TransportRequest]]:
    """Fake transport: VISION_VERIFY replays vision_texts; TEXT_REASON answers from grid."""
    vision_requests: list[TransportRequest] = []
    vision_iter = iter(vision_texts)

    def handler(request: TransportRequest) -> TransportResponse:
        if request.model_role == ModelRole.VISION_VERIFY:
            vision_requests.append(request)
            content = next(vision_iter, '{"text": null}')
        else:
            content = default_answer
            for needle, answer in answer_when_seen.items():
                if needle in request.user_prompt:
                    content = answer
                    break
        return TransportResponse(
            content=content, prompt_tokens=10, completion_tokens=5, total_tokens=15
        )

    return FakeModelTransport(handler=handler), vision_requests


def _router(
    gateway: ModelGateway,
    *,
    max_attempts: int = 2,
    margin_px: int = 8,
    max_cells_per_round: int = 3,
    verification_mode: VerificationMode = VerificationMode.OFF,
) -> Stage2Router:
    return Stage2Router(
        gateway=gateway,
        verification_mode=verification_mode,
        rerecognizer=LocalRerecognizer(
            gateway=gateway,
            max_attempts=max_attempts,
            margin_px=margin_px,
            max_cells_per_round=max_cells_per_round,
        ),
    )


def test_crop_cell_image_adds_margin_and_upscales_2x_and_4x(tmp_path: Path) -> None:
    page = _make_page(tmp_path, red_rect=(100, 100, 139, 119))

    two_x = crop_cell_image(page, [100, 100, 140, 120], scale=2, margin_px=8)
    four_x = crop_cell_image(page, [100, 100, 140, 120], scale=4, margin_px=8)

    assert two_x is not None and four_x is not None
    # bbox 40x20 + 8px margin on every side = 56x36 original pixels.
    assert (two_x.width, two_x.height) == (112, 72)
    assert (four_x.width, four_x.height) == (224, 144)
    assert two_x.mime_type == "image/png"

    decoded = _decode(two_x)
    assert decoded.size == (112, 72)
    # Margin area is white page background; the bbox centre is the red cell.
    assert decoded.getpixel((2, 2)) == (255, 255, 255)
    assert decoded.getpixel((56, 36)) == (255, 0, 0)


def test_crop_cell_image_clamps_margin_and_bbox_to_page_bounds(tmp_path: Path) -> None:
    page = _make_page(tmp_path)

    encoded = crop_cell_image(page, [380, 280, 410, 320], scale=2, margin_px=8)

    assert encoded is not None
    # Clamped crop is [372, 272, 400, 300] => 28x28 original pixels.
    assert (encoded.width, encoded.height) == (56, 56)


def test_crop_cell_image_caps_upscaled_output_to_max_edge(tmp_path: Path) -> None:
    page = _make_page(tmp_path)

    encoded = crop_cell_image(page, [0, 0, 400, 300], scale=4, margin_px=8, max_edge=800)

    assert encoded is not None
    assert (encoded.width, encoded.height) == (800, 600)


def test_crop_cell_image_returns_none_for_missing_or_invalid_bbox(tmp_path: Path) -> None:
    page = _make_page(tmp_path)

    invalid_bboxes: list[list[float] | None] = [
        None,
        [10.0, 10.0, 30.0],
        [500.0, 500.0, 600.0, 600.0],
        [10.0, 10.0, 10.0, 30.0],
        [float("nan"), 10.0, 30.0, 30.0],
        [50.0, 50.0, 20.0, 20.0],
    ]
    for bbox in invalid_bboxes:
        assert crop_cell_image(page, bbox, scale=2, margin_px=8) is None, bbox


def test_uncertain_target_cell_triggers_2x_local_rerecognition_and_writes_back(
    tmp_path: Path,
) -> None:
    page = _make_page(tmp_path)
    artifact = _revenue_artifact(revenue_text=None, revenue_uncertain=True)
    transport, vision_requests = _grid_aware_handler(
        vision_texts=['{"text": "1,234.56"}'],
        answer_when_seen={'"1,234.56"': "1234.56"},
    )
    router = _router(_make_gateway(tmp_path, transport), verification_mode=VerificationMode.SAMPLE)

    res = router.solve(_revenue_question(), [artifact], preserved_pages=[page])

    assert res.status == "ok"
    assert res.answer == "1234.56"
    assert res.local_rerecognition_attempts == 1
    assert "uncertain_cell" in res.local_rerecognition_triggers
    assert res.local_rerecognition_corrected is True
    assert res.confidence is not None
    assert "rerecognition_corrected" in res.confidence.reasons
    assert res.confidence.additional_samples == 2
    assert res.confidence.majority is True  # Requires both stages to see the accepted grid.

    assert len(vision_requests) == 1
    outbound = vision_requests[0]
    assert outbound.question_id == "q_rev"
    assert len(outbound.images) == 1
    # 40x20 bbox + 8px default margin => 56x36, upscaled 2x.
    assert (outbound.images[0].width, outbound.images[0].height) == (112, 72)
    # Local re-recognition never re-runs whole-page extraction.
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 0
    # The shared Stage 1 artifact is never mutated.
    assert artifact.tables[0].cells[3].text is None


def test_escalates_from_2x_to_4x_and_stops_at_retry_cap(tmp_path: Path) -> None:
    page = _make_page(tmp_path)
    artifact = _revenue_artifact(revenue_text=None, revenue_uncertain=True)

    # First 2x returns null/uncertain; second 4x returns clean value.
    transport_ok, reqs_ok = _grid_aware_handler(
        vision_texts=['{"text": null, "uncertain": true}', '{"text": "1,234.56"}'],
        answer_when_seen={'"1,234.56"': "1234.56"},
    )
    res_ok = _router(_make_gateway(tmp_path, transport_ok), max_attempts=2).solve(
        _revenue_question("q_escalate"),
        [artifact],
        preserved_pages=[page],
    )
    assert res_ok.status == "ok"
    assert res_ok.answer == "1234.56"
    assert res_ok.local_rerecognition_attempts == 2
    assert res_ok.local_rerecognition_corrected is True
    assert len(reqs_ok) == 2
    assert (reqs_ok[0].images[0].width, reqs_ok[0].images[0].height) == (112, 72)
    assert (reqs_ok[1].images[0].width, reqs_ok[1].images[0].height) == (224, 144)
    assert "CropScale: 2x" in reqs_ok[0].user_prompt
    assert "CropScale: 4x" in reqs_ok[1].user_prompt

    # When both 2x and 4x fail, loop stops strictly at max_attempts without looping forever.
    transport_cap, reqs_cap = _grid_aware_handler(
        vision_texts=[
            '{"text": null, "uncertain": true}',
            '{"text": null, "uncertain": true}',
            '{"text": "999"}',
        ],
        answer_when_seen={'"999"': "999"},
    )
    res_cap = _router(_make_gateway(tmp_path, transport_cap), max_attempts=2).solve(
        _revenue_question("q_cap"),
        [artifact],
        preserved_pages=[page],
    )
    assert res_cap.status == "failed"
    assert res_cap.local_rerecognition_attempts == 2
    assert res_cap.local_rerecognition_corrected is False
    assert len(reqs_cap) == 2


def test_validation_failure_triggers_local_rerecognition_and_recovers(tmp_path: Path) -> None:
    page = _make_page(tmp_path)
    # Non-uncertain cell with garbled numeric OCR text causes AnswerValidator failure.
    artifact = _revenue_artifact(revenue_text="1,23O.56", revenue_uncertain=False)
    transport, vision_requests = _grid_aware_handler(
        vision_texts=['{"text": "1,230.56"}'],
        answer_when_seen={'"1,23O.56"': "123O.56", '"1,230.56"': "1230.56"},
    )
    res = _router(_make_gateway(tmp_path, transport)).solve(
        _revenue_question("q_val"),
        [artifact],
        preserved_pages=[page],
    )

    assert res.status == "ok"
    assert res.answer == "1230.56"
    assert res.local_rerecognition_attempts == 1
    assert "validation_failed" in res.local_rerecognition_triggers
    assert res.local_rerecognition_corrected is True
    assert len(vision_requests) == 1


def test_high_risk_fields_trigger_only_when_low_confidence(tmp_path: Path) -> None:
    page = _make_page(tmp_path)

    # 1. Grounded high-risk amount ("1,234.56元" matches "1234.56") -> 0 VISION_VERIFY calls.
    clean_art = _revenue_artifact(revenue_text="1,234.56元", revenue_uncertain=False)
    clean_transport, clean_reqs = _grid_aware_handler(
        vision_texts=[],
        answer_when_seen={'"1,234.56元"': "1234.56"},
    )
    res_clean = _router(_make_gateway(tmp_path, clean_transport)).solve(
        _revenue_question("q_clean"),
        [clean_art],
        preserved_pages=[page],
    )
    assert res_clean.status == "ok"
    assert res_clean.answer == "1234.56"
    assert res_clean.local_rerecognition_attempts == 0
    assert res_clean.local_rerecognition_triggers == ()
    assert len(clean_reqs) == 0

    # 2. High-risk ID / percentage / date with ungrounded initial answer -> triggers & corrects.
    cases = [
        (
            "q_id",
            "该合同的合同编号是多少？",
            AnswerFormat.STRING,
            "合同编号",
            "HT-2026-009",
            "HT-2026-001",
        ),
        (
            "q_pct",
            "2023年毛利率百分比是多少？",
            AnswerFormat.STRING,
            "毛利率",
            "38.5%",
            "32.5%",
        ),
        (
            "q_date",
            "合同签发日期是什么时候？",
            AnswerFormat.STRING,
            "签发日期",
            "2023-05-09",
            "2023-05-01",
        ),
    ]
    for qid, q_text, fmt, col_name, wrong_ans, right_ans in cases:
        grid = TableGrid(
            table_id="t1",
            title="合同信息",
            row_count=2,
            col_count=2,
            header_row_count=1,
            cells=[
                TableCell(row=0, col=0, text="字段", bbox=[20, 60, 100, 100]),
                TableCell(row=0, col=1, text="值", bbox=[100, 60, 180, 100]),
                TableCell(row=1, col=0, text=col_name, bbox=[20, 100, 100, 120]),
                TableCell(row=1, col=1, text=right_ans, bbox=[100, 100, 180, 120]),
            ],
        )
        art = PageArtifact(
            document_key="doc_rr_001",
            document_hash="c" * 64,
            page_index=0,
            tables=[grid],
            stage="stage1_page_extract",
            stage_version="1.0",
            model_id="qwen-vl-max",
            prompt_hash="p" * 16,
        )
        q = Question(
            id=qid,
            document_key="doc_rr_001",
            question_type=QuestionType.EXTRACT,
            question=q_text,
            table_hint="合同信息",
            answer_format=fmt,
        )
        # First TEXT_REASON call hallucinates wrong_ans (ungrounded against right_ans).
        call_counter = {"n": 0}
        vision_calls: list[TransportRequest] = []

        def _handler(
            req: TransportRequest,
            *,
            _wrong: str = wrong_ans,
            _right: str = right_ans,
            _ctr: dict[str, int] = call_counter,
            _vreqs: list[TransportRequest] = vision_calls,
        ) -> TransportResponse:
            if req.model_role == ModelRole.VISION_VERIFY:
                _vreqs.append(req)
                return TransportResponse(
                    content=f'{{"text": "{_right}"}}',
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                )
            _ctr["n"] += 1
            return TransportResponse(
                content=_wrong if _ctr["n"] == 1 else _right,
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            )

        res = _router(_make_gateway(tmp_path, FakeModelTransport(handler=_handler))).solve(
            q, [art], preserved_pages=[page]
        )
        assert res.status == "ok"
        assert res.answer == right_ans
        assert res.local_rerecognition_attempts == 1
        assert "high_risk_low_confidence" in res.local_rerecognition_triggers
        assert res.local_rerecognition_corrected is True
        assert len(vision_calls) == 1


def test_thinking_sandbox_writes_back_uncertain_cell_and_recomputes_decimal(
    tmp_path: Path,
) -> None:
    page = _make_page(tmp_path)
    artifact = _revenue_artifact(revenue_text=None, revenue_uncertain=True)
    code = (
        "from decimal import Decimal\n"
        "total = Decimal('0')\n"
        "for row in TABLES[0]['cells']:\n"
        "    if row['col'] == 1 and row['row'] >= 1:\n"
        "        val = row['text']\n"
        "        if val is None:\n"
        "            raise ValueError('missing cell value')\n"
        "        total += Decimal(val.replace(',', ''))\n"
        "RESULT = str(total)\n"
    )

    def handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_VERIFY:
            return TransportResponse(
                content='{"text": "250.25"}', prompt_tokens=10, completion_tokens=5, total_tokens=15
            )
        if req.stage == "stage2_thinking_fallback":
            return TransportResponse(
                content="50", prompt_tokens=10, completion_tokens=5, total_tokens=15
            )
        return TransportResponse(
            content=f"```python\n{code}\n```",
            prompt_tokens=10,
            completion_tokens=15,
            total_tokens=25,
        )

    transport = FakeModelTransport(handler=handler)
    res = _router(_make_gateway(tmp_path, transport)).solve(
        Question(
            id="q_think",
            document_key="doc_rr_001",
            question_type=QuestionType.THINKING,
            question="2023年营业收入和净利润合计是多少元？",
            table_hint="利润表",
            answer_format=AnswerFormat.NUMBER,
        ),
        [artifact],
        preserved_pages=[page],
    )

    assert res.status == "ok"
    assert res.answer == "300.25"
    assert res.solver_path == "thinking_python"
    assert res.fallback_no_python is False
    assert res.local_rerecognition_attempts == 1
    assert res.local_rerecognition_corrected is True
    assert transport.count_calls(ModelRole.VISION_VERIFY) == 1


def test_missing_bbox_and_missing_page_degrade_safely_without_vision_calls(
    tmp_path: Path,
) -> None:
    page = _make_page(tmp_path)
    no_bbox_art = _revenue_artifact(revenue_text="100", revenue_uncertain=True, revenue_bbox=None)
    transport, reqs = _grid_aware_handler(
        vision_texts=['{"text": "999"}'],
        answer_when_seen={'"100"': "100"},
    )
    res_no_bbox = _router(_make_gateway(tmp_path, transport)).solve(
        _revenue_question("q_nobbox"),
        [no_bbox_art],
        preserved_pages=[page],
    )
    assert res_no_bbox.status == "ok"
    assert res_no_bbox.answer == "100"
    assert res_no_bbox.local_rerecognition_attempts == 0
    assert res_no_bbox.local_rerecognition_skip_reason == "no_usable_bbox"
    assert "uncertain_cell" in res_no_bbox.local_rerecognition_triggers
    assert len(reqs) == 0

    with_bbox_art = _revenue_artifact(revenue_text="100", revenue_uncertain=True)
    res_no_page = _router(_make_gateway(tmp_path, transport)).solve(
        _revenue_question("q_nopage"),
        [with_bbox_art],
        preserved_pages=[],
    )
    assert res_no_page.status == "ok"
    assert res_no_page.answer == "100"
    assert res_no_page.local_rerecognition_attempts == 0
    assert res_no_page.local_rerecognition_skip_reason == "missing_preserved_page"
    assert len(reqs) == 0


def test_vision_verify_error_records_skip_reason_and_preserves_initial_result(
    tmp_path: Path,
) -> None:
    page = _make_page(tmp_path)
    artifact = _revenue_artifact(revenue_text="100", revenue_uncertain=True)

    def handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_VERIFY:
            raise RuntimeError("transient parse failure")
        return TransportResponse(
            content="100", prompt_tokens=10, completion_tokens=5, total_tokens=15
        )

    transport = FakeModelTransport(handler=handler)
    res = _router(_make_gateway(tmp_path, transport)).solve(
        _revenue_question("q_verr"),
        [artifact],
        preserved_pages=[page],
    )
    assert res.status == "ok"
    assert res.answer == "100"
    assert res.local_rerecognition_attempts == 0
    assert res.local_rerecognition_skip_reason == "vision_verify_error"
    assert res.local_rerecognition_corrected is False


def test_budget_exceeded_propagates_from_local_rerecognition(tmp_path: Path) -> None:
    page = _make_page(tmp_path)
    artifact = _revenue_artifact(revenue_text=None, revenue_uncertain=True)
    transport, _ = _grid_aware_handler(
        vision_texts=['{"text": "1,234.56"}'],
        answer_when_seen={'"1,234.56"': "1234.56"},
    )
    # 1 call consumed by initial TEXT_REASON; budget blocks the subsequent VISION_VERIFY call.
    gateway = _make_gateway(tmp_path, transport, max_calls=1)
    with pytest.raises(BudgetExceededError):
        _router(gateway).solve(
            _revenue_question("q_budget"),
            [artifact],
            preserved_pages=[page],
        )


def test_run_pipeline_local_rerecognition_e2e_and_health_report(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    docs_dir = dataset_dir / "docs"
    work_dir = tmp_path / "work"
    create_synthetic_image(docs_dir / "invoice_a.png", width=400, height=300, label="INVOICE")

    write_questions_workbook(
        dataset_dir / "questions.xlsx",
        [
            SyntheticQuestionRow(
                id="q01",
                file_name="invoice_a.png",
                question_type="extract",
                question="2023年营业收入是多少元？",
                table_hint="汇总表",
                answer_format="number",
            ),
            SyntheticQuestionRow(
                id="q02",
                file_name="invoice_a.png",
                question_type="extract",
                question="合同编号是多少？",
                table_hint="汇总表",
                answer_format="string",
            ),
            SyntheticQuestionRow(
                id="q03",
                file_name="invoice_a.png",
                question_type="extract",
                question="公司简称是什么？",
                table_hint="汇总表",
                answer_format="string",
            ),
            SyntheticQuestionRow(
                id="q04",
                file_name="invoice_a.png",
                question_type="extract",
                question="备注说明是什么？",
                table_hint="汇总表",
                answer_format="string",
            ),
        ],
    )
    write_submission_template(dataset_dir / "template.xlsx", ["q01", "q02", "q03", "q04"])

    stage1_payload = {
        "page_context_text": "财务汇总",
        "tables": [
            {
                "table_id": "t1",
                "title": "汇总表",
                "row_count": 5,
                "col_count": 2,
                "header_row_count": 1,
                "cells": [
                    {"row": 0, "col": 0, "text": "项目", "bbox": [20, 20, 100, 50]},
                    {"row": 0, "col": 1, "text": "数值", "bbox": [100, 20, 200, 50]},
                    {"row": 1, "col": 0, "text": "营业收入", "bbox": [20, 60, 100, 90]},
                    {
                        "row": 1,
                        "col": 1,
                        "text": None,
                        "bbox": [100, 60, 140, 80],
                        "uncertain": True,
                    },
                    {"row": 2, "col": 0, "text": "合同编号", "bbox": [20, 100, 100, 130]},
                    {
                        "row": 2,
                        "col": 1,
                        "text": "HT-2026-001",
                        "bbox": [100, 100, 160, 120],
                        "uncertain": False,
                    },
                    {"row": 3, "col": 0, "text": "公司简称", "bbox": [20, 140, 100, 170]},
                    {
                        "row": 3,
                        "col": 1,
                        "text": "星河科技",
                        "bbox": [100, 140, 180, 170],
                        "uncertain": False,
                    },
                    {"row": 4, "col": 0, "text": "备注说明", "bbox": [20, 180, 100, 210]},
                    {
                        "row": 4,
                        "col": 1,
                        "text": "待核对",
                        "bbox": None,
                        "uncertain": True,
                    },
                ],
            }
        ],
    }

    q02_text_calls = {"n": 0}
    vision_verify_requests: list[TransportRequest] = []

    def handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            content = json.dumps(stage1_payload, ensure_ascii=False)
        elif req.model_role == ModelRole.VISION_VERIFY:
            vision_verify_requests.append(req)
            if req.question_id == "q01":
                content = '{"text": "8,888.50", "uncertain": false}'
            else:
                content = '{"text": "HT-2026-001", "uncertain": false}'
        elif req.question_id == "q01":
            content = "8888.5" if '"8,888.50"' in req.user_prompt else "无法确定"
        elif req.question_id == "q02":
            q02_text_calls["n"] += 1
            # First answer hallucinates an ungrounded ID; second answer after verify fixes it.
            content = "HT-2026-999" if q02_text_calls["n"] == 1 else "HT-2026-001"
        elif req.question_id == "q03":
            content = "星河科技"
        else:
            content = "待核对"
        return TransportResponse(
            content=content,
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
        )

    transport = FakeModelTransport(handler=handler)
    cfg = load_config(
        env={
            "TTR_DATASET_DIR": str(dataset_dir),
            "TTR_QUESTIONS_FILE": "questions.xlsx",
            "TTR_TEMPLATE_FILE": "template.xlsx",
            "TTR_DOCUMENTS_DIR": "docs",
            "TTR_WORK_DIR": str(work_dir),
            "TTR_ENABLE_LOCAL_RERECOGNITION": "true",
            "TTR_LOCAL_RERECOGNITION_MAX_ATTEMPTS": "2",
            "TTR_LOCAL_RERECOGNITION_MARGIN_PX": "8",
        }
    )

    summary = run_pipeline(cfg, transport, run_id="run_l4_e2e")
    assert summary.succeeded_count == 4
    assert summary.failed_count == 0
    transport.assert_no_filename_leak(["invoice_a.png"])

    # Whole-page extraction ran once; local re-recognition ran only for q01 & q02.
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 1
    assert len(vision_verify_requests) == 2
    by_qid = {r.question_id: r for r in vision_verify_requests}
    # q01 bbox 40x20 + 8px margin => 56x36 @ 2x => 112x72
    assert (by_qid["q01"].images[0].width, by_qid["q01"].images[0].height) == (112, 72)
    # q02 bbox 60x20 + 8px margin => 76x36 @ 2x => 152x72
    assert (by_qid["q02"].images[0].width, by_qid["q02"].images[0].height) == (152, 72)

    assert summary.health_report_json_path is not None
    assert summary.health_report_md_path is not None
    report_data = json.loads(summary.health_report_json_path.read_text(encoding="utf-8"))
    lr = report_data["local_rerecognition"]
    assert lr["enabled"] is True
    assert lr["evaluated_count"] == 4
    assert lr["triggered_count"] == 2
    assert lr["corrected_count"] == 2
    assert lr["skipped_count"] == 1
    assert lr["trigger_rate"] == 0.5
    assert lr["correction_rate"] == 1.0

    md_text = summary.health_report_md_path.read_text(encoding="utf-8")
    assert "50.00%" in md_text
    assert "100.00%" in md_text


@pytest.mark.parametrize(
    ("reads", "answer", "scales"),
    [
        (['{"text":"10"}'], "10", [2]),
        (['{"text":"18"}', '{"text":"10"}'], "10", [2, 4]),
        (['{"text":"18"}', '{"text":null}'], "19", [2, 4]),
    ],
)
def test_subtotal_discrepancy_only_rereads_intersection_and_solves_consistent_view(
    tmp_path: Path,
    reads: list[str],
    answer: str,
    scales: list[int],
) -> None:
    table = synthetic_grid(
        [
            ["项目", "一月", "二月", "Total"],
            ["甲", "19", "20", "30"],
            ["乙", "30", "40", "70"],
            ["合计", "40", "60", "100"],
        ]
    )
    artifact = _revenue_artifact(revenue_text="0", revenue_uncertain=False).model_copy(
        update={"tables": [table]}
    )
    transport, requests = _grid_aware_handler(
        vision_texts=reads,
        answer_when_seen={'"text": "10"': "10", '"text": "18"': "18", '"text": "19"': "19"},
    )
    result = _router(_make_gateway(tmp_path, transport)).solve(
        _revenue_question(), artifact, preserved_pages=[_make_page(tmp_path)]
    )
    assert result.answer == answer
    assert len(requests) == len(scales)
    for request, scale in zip(requests, scales, strict=True):
        assert "Row: 1\nCol: 1\n" in request.user_prompt
        assert f"CropScale: {scale}x" in request.user_prompt
    assert all(
        '"text": "18"' not in r.user_prompt
        for r in transport.requests
        if r.model_role == ModelRole.TEXT_REASON
    )
    assert table.cells[5].text == "19"
    assert result.subtotal_checks[0].initial_passed is False
    assert result.subtotal_checks[0].final_passed == (answer == "10")


def test_one_axis_failure_checks_unread_cells_within_round_budget(tmp_path: Path) -> None:
    table = synthetic_grid(
        [["项目", "金额"], ["甲", "3"], ["乙", "4"], ["丙", "55"], ["小计", "12"]]
    )
    artifact = _revenue_artifact(revenue_text="0", revenue_uncertain=False).model_copy(
        update={"tables": [table]}
    )
    transport, requests = _grid_aware_handler(
        vision_texts=['{"text":"12"}', '{"text":"3"}', '{"text":"4"}', '{"text":"5"}'],
        answer_when_seen={'"text": "5"': "5", '"text": "55"': "55"},
    )
    result = _router(_make_gateway(tmp_path, transport), max_cells_per_round=2).solve(
        _revenue_question(), artifact, preserved_pages=[_make_page(tmp_path)]
    )
    assert result.answer == "5"
    assert len(requests) == 4
    assert result.subtotal_checks[0].final_passed


def test_failed_solve_on_repaired_table_cannot_submit_the_old_answer(tmp_path: Path) -> None:
    table = synthetic_grid(
        [
            ["项目", "一月", "二月", "合计"],
            ["甲", "19", "20", "30"],
            ["乙", "30", "40", "70"],
            ["合计", "40", "60", "100"],
        ]
    )
    artifact = _revenue_artifact(revenue_text="0", revenue_uncertain=False).model_copy(
        update={"tables": [table]}
    )
    transport, _ = _grid_aware_handler(
        vision_texts=['{"text":"10"}'],
        answer_when_seen={'"text": "19"': "19"},
    )
    result = _router(_make_gateway(tmp_path, transport), max_attempts=1).solve(
        _revenue_question(), artifact, preserved_pages=[_make_page(tmp_path)]
    )
    assert result.subtotal_checks[0].final_passed
    assert result.status == "failed"
    assert result.answer is None


def test_subtotal_and_uncertain_answer_cell_share_the_round_budget(tmp_path: Path) -> None:
    table = synthetic_grid(
        [
            ["项目", "一月", "二月", "合计", "备注"],
            ["营业收入", "19", "20", "30", "未核对"],
            ["乙", "30", "40", "70", "稳定"],
            ["合计", "40", "60", "100", "正常"],
        ]
    )
    table.cells[9] = table.cells[9].model_copy(update={"uncertain": True})
    artifact = _revenue_artifact(revenue_text="0", revenue_uncertain=False).model_copy(
        update={"tables": [table]}
    )
    question = _revenue_question(answer_format=AnswerFormat.STRING).model_copy(
        update={"question": "营业收入的备注是什么？"}
    )
    transport, requests = _grid_aware_handler(
        vision_texts=['{"text":"10"}', '{"text":"已核对"}'],
        answer_when_seen={'"text": "已核对"': "已核对", '"text": "未核对"': "未核对"},
    )
    result = _router(
        _make_gateway(tmp_path, transport), max_attempts=1, max_cells_per_round=2
    ).solve(question, artifact, preserved_pages=[_make_page(tmp_path)])
    assert result.answer == "已核对"
    assert result.subtotal_checks[0].final_passed
    assert len(requests) == 2
    assert "Row: 1\nCol: 1\n" in requests[0].user_prompt
    assert "Row: 1\nCol: 4\n" in requests[1].user_prompt
