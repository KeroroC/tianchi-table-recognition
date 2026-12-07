"""End-to-end CLI tests for the T1 minimal vertical loop."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from openpyxl import load_workbook

from tests.fakes import FakeModelTransport
from tests.fixtures_factory import (
    SyntheticQuestionRow,
    create_synthetic_image,
    create_synthetic_image_with_exif,
    create_synthetic_scanned_pdf,
    create_synthetic_table_page,
    create_synthetic_text_pdf,
    synthetic_grid,
    write_questions_workbook,
    write_submission_template,
)
from tianchi_table_recognition.cli import EXIT_BUDGET_EXCEEDED, EXIT_ERROR, EXIT_OK, main
from tianchi_table_recognition.gateway import TransportRequest, TransportResponse
from tianchi_table_recognition.models import ModelRole


def _build_synthetic_dataset(tmp_path: Path) -> tuple[Path, list[str]]:
    dataset_dir = tmp_path / "synthetic_dataset"
    docs_dir = dataset_dir / "docs"
    create_synthetic_image(docs_dir / "secret_balance_sheet_2024.png", label="BAL-2024")
    create_synthetic_image(docs_dir / "confidential_orders_q1.png", label="ORD-Q1")

    rows = [
        SyntheticQuestionRow(
            id="001",
            file_name="secret_balance_sheet_2024.png",
            question_type="extract",
            question="公司证券代码是多少？",
            table_hint="基本信息表",
            answer_format="string",
        ),
        SyntheticQuestionRow(
            id="002",
            file_name="secret_balance_sheet_2024.png",
            question_type="extract",
            question="报告截止日期是什么？",
            table_hint="基本信息表",
            answer_format="string",
        ),
        SyntheticQuestionRow(
            id="003",
            file_name="confidential_orders_q1.png",
            question_type="订单编号是多少？",
            question="订单编号是多少？",
            table_hint="订单明细",
            answer_format="string",
        ),
        SyntheticQuestionRow(
            id="004",
            file_name="confidential_orders_q1.png",
            question_type="extract",
            question="各地区金额JSON",
            table_hint="订单明细",
            answer_format="json",
        ),
    ]
    write_questions_workbook(dataset_dir / "tests.xlsx", rows)
    template_ids = ["001", "002", "003", "004"]
    write_submission_template(dataset_dir / "submission_template.xlsx", template_ids)
    return dataset_dir, ["secret_balance_sheet_2024.png", "confidential_orders_q1.png"]


def _make_fake_transport() -> FakeModelTransport:
    stage1_payload = json.dumps(
        {
            "page_context_text": "合成表格页面上下文",
            "tables": [
                {
                    "table_id": "t1",
                    "title": "明细表",
                    "row_count": 3,
                    "col_count": 2,
                    "header_row_count": 1,
                    "cells": [
                        {"row": 0, "col": 0, "text": "字段", "uncertain": False},
                        {"row": 0, "col": 1, "text": "值", "uncertain": False},
                        {"row": 1, "col": 0, "text": "代码", "uncertain": False},
                        {"row": 1, "col": 1, "text": "00123", "uncertain": False},
                        {"row": 2, "col": 0, "text": "日期", "uncertain": False},
                        {"row": 2, "col": 1, "text": "2024-03-01", "uncertain": False},
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )
    return FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: stage1_payload},
        question_responses={
            "001": " 00123 ",
            "002": "2024-03-01",
            "003": "12345678901234567890",
            "004": '{"north":100}',
        },
    )


def test_e2e_cli_run_caches_stage1_strips_filenames_logs_ledger_and_exports_strict_xlsx(
    tmp_path: Path,
) -> None:
    dataset_dir, forbidden_filenames = _build_synthetic_dataset(tmp_path)
    work_dir = tmp_path / "work"
    out_xlsx = work_dir / "submissions" / "final_submission.xlsx"
    transport = _make_fake_transport()

    exit_code = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "e2e_run_1",
            "--output",
            str(out_xlsx),
        ],
        transport=transport,
    )

    assert exit_code == 0
    # 2 unique Source Documents -> 2 vision_extract calls; 4 questions -> 4 text_reason calls
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 2
    assert transport.count_calls(ModelRole.TEXT_REASON) == 4
    transport.assert_no_filename_leak(forbidden_filenames)

    # Check run metadata recorded dirty question_type normalization warning
    run_meta = json.loads(
        (work_dir / "runs" / "e2e_run_1" / "run_meta.json").read_text(encoding="utf-8")
    )
    assert len(run_meta["normalization_warnings"]) == 1
    assert run_meta["normalization_warnings"][0]["question_id"] == "003"
    assert run_meta["normalization_warnings"][0]["normalized_question_type"] == "extract"

    # Check audit ledger entries
    ledger_lines = [
        json.loads(line)
        for line in (work_dir / "runs" / "e2e_run_1" / "audit_ledger.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(ledger_lines) == 6
    assert {entry["model_role"] for entry in ledger_lines} == {"vision_extract", "text_reason"}

    # Read back Excel Submission and verify @ pure text cells
    wb = load_workbook(out_xlsx, data_only=False)
    try:
        ws = wb.active
        assert ws is not None
        rows = [
            (ws.cell(r, 1).value, ws.cell(r, 2).value, ws.cell(r, 2).number_format)
            for r in range(1, ws.max_row + 1)
        ]
        assert rows == [
            ("id", "answer", "@"),
            ("001", "00123", "@"),
            ("002", "2024-03-01", "@"),
            ("003", "12345678901234567890", "@"),
            ("004", '{"north":100}', "@"),
        ]
    finally:
        wb.close()

    # Second run with same parameters hits Stage 1 disk cache -> 0 additional vision_extract calls
    out_xlsx_2 = work_dir / "submissions" / "final_submission_2.xlsx"
    exit_code_2 = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "e2e_run_2",
            "--output",
            str(out_xlsx_2),
        ],
        transport=transport,
    )
    assert exit_code_2 == 0
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 2
    assert transport.count_calls(ModelRole.TEXT_REASON) == 8


@pytest.mark.parametrize("command", ["run", "export"])
@pytest.mark.parametrize(
    ("template_ids", "errors"),
    [
        ([], ["empty"]),
        (["001", "002", "003", "004", "001"], ["duplicate", "001"]),
        (["001", "002", "003"], ["missing", "004"]),
        (["001", "002", "003", "004", "999"], ["unexpected", "999"]),
        (["999", "002", "003", "004"], ["missing", "001", "unexpected", "999"]),
    ],
)
def test_invalid_template_rejected_before_calls_or_output_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str,
    template_ids: list[str], errors: list[str],
) -> None:
    dataset, _ = _build_synthetic_dataset(tmp_path)
    output = tmp_path / "submission.xlsx"
    args = [
        "--run-id", "check", "--dataset-dir", str(dataset), "--documents-dir", "docs",
        "--work-dir", str(tmp_path / "work"), "--output", str(output),
    ]
    fake = _make_fake_transport()
    if command == "export":
        assert main(["run", *args], transport=fake) == EXIT_OK
    else:
        output.write_bytes(b"prior submission")
    original = output.read_bytes()
    calls = fake.count_calls()
    write_submission_template(dataset / "submission_template.xlsx", template_ids)

    assert main([command, *args], transport=fake) == EXIT_ERROR
    stderr = capsys.readouterr().err.lower()
    assert all(fragment in stderr for fragment in errors), stderr
    assert output.read_bytes() == original
    assert fake.count_calls() == calls


@pytest.mark.parametrize("partial", [False, True])
def test_reordered_template_uses_full_question_ids_and_preserves_template_order(
    tmp_path: Path, partial: bool,
) -> None:
    dataset, _ = _build_synthetic_dataset(tmp_path)
    ordered = ["004", "003", "002", "001"]
    write_submission_template(dataset / "submission_template.xlsx", ordered)
    args = [
        "--run-id", "order", "--dataset-dir", str(dataset), "--documents-dir", "docs",
        "--work-dir", str(tmp_path / "work"), "--output", str(tmp_path / "answers.xlsx"),
    ]
    subset = ["--ids", "001,003", "--allow-partial"] if partial else []
    assert main(["run", *args, *subset], transport=_make_fake_transport()) == EXIT_OK
    output = tmp_path / ("answers_partial.xlsx" if partial else "answers.xlsx")
    wb = load_workbook(output, read_only=True)
    try:
        assert wb.active is not None
        assert [row[0] for row in list(wb.active.values)[1:]] == (
            ["003", "001"] if partial else ordered
        )
    finally:
        wb.close()


def test_e2e_cli_ids_subset_gate_and_allow_partial_and_env_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_dir, _ = _build_synthetic_dataset(tmp_path)
    work_dir = tmp_path / "work"
    monkeypatch.setenv("TTR_DATASET_DIR", str(dataset_dir))
    monkeypatch.setenv("TTR_DOCUMENTS_DIR", "docs")
    monkeypatch.setenv("TTR_WORK_DIR", str(work_dir))

    transport = _make_fake_transport()
    strict_out = work_dir / "submissions" / "subset.xlsx"

    # Subset --ids without --allow-partial must refuse export and print missing IDs
    rc_blocked = main(
        [
            "run",
            "--ids",
            "001,003",
            "--run-id",
            "subset_run",
            "--output",
            str(strict_out),
        ],
        transport=transport,
    )
    assert rc_blocked != 0
    assert not strict_out.exists()
    captured = capsys.readouterr()
    assert "002" in captured.err and "004" in captured.err

    # Export existing subset run with --allow-partial succeeds and tags filename with partial
    rc_partial = main(
        [
            "export",
            "--run-id",
            "subset_run",
            "--allow-partial",
            "--output",
            str(strict_out),
        ]
    )
    assert rc_partial == 0
    partial_path = work_dir / "submissions" / "subset_partial.xlsx"
    assert partial_path.exists()

    wb = load_workbook(partial_path, data_only=False)
    try:
        ws = wb.active
        assert ws is not None
        assert list(ws.iter_rows(values_only=True)) == [
            ("id", "answer"),
            ("001", "00123"),
            ("003", "12345678901234567890"),
        ]
    finally:
        wb.close()


def test_e2e_cli_fails_fast_on_non_compliant_text_reason_model(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_dir, _ = _build_synthetic_dataset(tmp_path)
    work_dir = tmp_path / "work"
    transport = _make_fake_transport()

    rc = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--text-reason-model",
            "gpt-4o",
            "--allow-partial",
        ],
        transport=transport,
    )

    assert rc != 0
    assert transport.count_calls() == 0
    captured = capsys.readouterr()
    assert "qwen" in captured.err


def test_gitignore_blocks_secrets_caches_runs_and_submissions() -> None:
    ignored_paths = [
        ".env",
        ".env.local",
        "work/runs/r1/results.json",
        "cache/page_artifacts/abc.json",
        "runs/run1/audit_ledger.jsonl",
        "submissions/final.xlsx",
        "data/tests.xlsx",
        "sample.xlsx",
    ]
    res = subprocess.run(
        ["git", "check-ignore", *ignored_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    matched = set(res.stdout.splitlines())
    assert set(ignored_paths) == matched


def test_e2e_cli_validator_normalizes_all_four_formats_and_repairs_broken_json(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "ds_t2"
    docs_dir = dataset_dir / "docs"
    forbidden = ["private_financial_report_t2.png"]
    create_synthetic_image(docs_dir / forbidden[0], label="FIN-T2")

    rows = [
        SyntheticQuestionRow(
            id="001",
            file_name=forbidden[0],
            question_type="extract",
            question="公告标题是什么？",
            table_hint="公告",
            answer_format="string",
        ),
        SyntheticQuestionRow(
            id="002",
            file_name=forbidden[0],
            question_type="extract",
            question="营业总收入是多少？",
            table_hint="财务",
            answer_format="number",
        ),
        SyntheticQuestionRow(
            id="003",
            file_name=forbidden[0],
            question_type="extract",
            question="同比增长率是多少？",
            table_hint="财务",
            answer_format="number",
        ),
        SyntheticQuestionRow(
            id="004",
            file_name=forbidden[0],
            question_type="extract",
            question="城市信息JSON",
            table_hint="地区",
            answer_format="json",
        ),
        SyntheticQuestionRow(
            id="005",
            file_name=forbidden[0],
            question_type="extract",
            question="明细数组JSON",
            table_hint="明细",
            answer_format="json_array",
        ),
    ]
    write_questions_workbook(dataset_dir / "tests.xlsx", rows)
    write_submission_template(
        dataset_dir / "submission_template.xlsx",
        ["001", "002", "003", "004", "005"],
    )

    stage1_payload = json.dumps(
        {
            "page_context_text": "【重要提示】公告",
            "tables": [
                {
                    "table_id": "t1",
                    "title": "财务表",
                    "row_count": 2,
                    "col_count": 2,
                    "header_row_count": 1,
                    "cells": [
                        {"row": 0, "col": 0, "text": "公司", "uncertain": False},
                        {"row": 0, "col": 1, "text": "收入", "uncertain": False},
                        {
                            "row": 1,
                            "col": 0,
                            "text": "深圳市腾讯计算机系统有限公司",
                            "uncertain": False,
                        },
                        {"row": 1, "col": 1, "text": "1,234.00", "uncertain": False},
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )

    def _handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            return TransportResponse(
                content=stage1_payload,
                prompt_tokens=100,
                completion_tokens=40,
                total_tokens=140,
            )
        if req.stage == "stage2_json_repair":
            return TransportResponse(
                content='[{"项":"甲"}]',
                prompt_tokens=50,
                completion_tokens=20,
                total_tokens=70,
            )
        answers = {
            "001": "答案：【重要提示】公告",
            "002": "1,234.00",
            "003": "25.0%",
            "004": '根据表格：\n```json\n{“城市”：“北京”，}\n```',
            "005": "[{项: 未闭合",
        }
        assert req.question_id is not None
        return TransportResponse(
            content=answers[req.question_id],
            prompt_tokens=60,
            completion_tokens=20,
            total_tokens=80,
        )

    work_dir = tmp_path / "work"
    out_xlsx = work_dir / "submissions" / "t2_submission.xlsx"
    transport = FakeModelTransport(handler=_handler)

    rc = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t2_run",
            "--output",
            str(out_xlsx),
        ],
        transport=transport,
    )

    assert rc == 0
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 1
    # 5 extract solves + 1 targeted stage2_json_repair for question 005
    assert transport.count_calls(ModelRole.TEXT_REASON) == 6
    repair_reqs = [r for r in transport.requests if r.stage == "stage2_json_repair"]
    assert len(repair_reqs) == 1
    assert repair_reqs[0].question_id == "005"
    transport.assert_no_filename_leak(forbidden)

    results_data = json.loads(
        (work_dir / "runs" / "t2_run" / "results.json").read_text(encoding="utf-8")
    )
    assert results_data["004"]["json_repaired"] is False
    assert results_data["005"]["json_repaired"] is True

    wb = load_workbook(out_xlsx, data_only=False)
    try:
        ws = wb.active
        assert ws is not None
        rows_out = [
            (ws.cell(r, 1).value, ws.cell(r, 2).value, ws.cell(r, 2).number_format)
            for r in range(1, ws.max_row + 1)
        ]
        assert rows_out == [
            ("id", "answer", "@"),
            ("001", "【重要提示】公告", "@"),
            ("002", "1234", "@"),
            ("003", "25%", "@"),
            ("004", '{"城市":"北京"}', "@"),
            ("005", '[{"项":"甲"}]', "@"),
        ]
    finally:
        wb.close()


def test_e2e_cli_strict_gate_blocks_validation_failures_and_allows_partial_export(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_dir = tmp_path / "ds_t2_fail"
    docs_dir = dataset_dir / "docs"
    create_synthetic_image(docs_dir / "doc_fail.png", label="FAIL-T2")

    rows = [
        SyntheticQuestionRow(
            id="001",
            file_name="doc_fail.png",
            question_type="extract",
            question="代码是多少？",
            table_hint=None,
            answer_format="string",
        ),
        SyntheticQuestionRow(
            id="002",
            file_name="doc_fail.png",
            question_type="extract",
            question="明细JSON",
            table_hint=None,
            answer_format="json",
        ),
        SyntheticQuestionRow(
            id="003",
            file_name="doc_fail.png",
            question_type="extract",
            question="公司全称是什么？",
            table_hint=None,
            answer_format="string",
        ),
    ]
    write_questions_workbook(dataset_dir / "tests.xlsx", rows)
    write_submission_template(dataset_dir / "submission_template.xlsx", ["001", "002", "003"])

    stage1_payload = json.dumps(
        {
            "page_context_text": "",
            "tables": [
                {
                    "table_id": "t1",
                    "title": "信息",
                    "row_count": 2,
                    "col_count": 2,
                    "header_row_count": 1,
                    "cells": [
                        {"row": 0, "col": 0, "text": "代码", "uncertain": False},
                        {"row": 0, "col": 1, "text": "公司", "uncertain": False},
                        {"row": 1, "col": 0, "text": "00123", "uncertain": False},
                        {
                            "row": 1,
                            "col": 1,
                            "text": "深圳市腾讯计算机系统有限公司",
                            "uncertain": False,
                        },
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )

    transport = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: stage1_payload},
        question_responses={
            "001": "00123",
            "002": "{unfixable broken json",
            "003": "深圳市 腾讯计算机系统有限公司",
        },
    )
    work_dir = tmp_path / "work"
    strict_out = work_dir / "submissions" / "strict.xlsx"

    rc_blocked = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t2_fail_run",
            "--output",
            str(strict_out),
        ],
        transport=transport,
    )
    assert rc_blocked != 0
    assert not strict_out.exists()
    err_text = capsys.readouterr().err
    assert "002" in err_text and "003" in err_text
    # At most 1 repair call for question 002 (none for 001/003)
    assert len([r for r in transport.requests if r.stage == "stage2_json_repair"]) == 1

    rc_partial = main(
        [
            "export",
            "--dataset-dir",
            str(dataset_dir),
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t2_fail_run",
            "--allow-partial",
            "--output",
            str(strict_out),
        ]
    )
    assert rc_partial == 0
    partial_out = work_dir / "submissions" / "strict_partial.xlsx"
    assert partial_out.exists()

    wb = load_workbook(partial_out, data_only=False)
    try:
        ws = wb.active
        assert ws is not None
        assert list(ws.iter_rows(values_only=True)) == [
            ("id", "answer"),
            ("001", "00123"),
        ]
    finally:
        wb.close()


def test_e2e_cli_multiformat_exif_short_pdf_and_long_native_scanned_pdfs(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "ds_t3"
    docs_dir = dataset_dir / "docs"
    forbidden = [
        "secret_photo_t3.jpg",
        "secret_scan_t3.webp",
        "secret_short_3p.pdf",
        "secret_long_native_10p.pdf",
        "secret_long_scanned_10p.pdf",
    ]
    jpg_path = create_synthetic_image_with_exif(
        docs_dir / forbidden[0],
        width=160,
        height=80,
        orientation=6,
        image_format="JPEG",
        label="JPG-T3",
    )
    webp_path = create_synthetic_image_with_exif(
        docs_dir / forbidden[1],
        width=200,
        height=100,
        orientation=6,
        image_format="WEBP",
        label="WEBP-T3",
    )
    jpg_bytes_before = jpg_path.read_bytes()
    webp_bytes_before = webp_path.read_bytes()

    create_synthetic_text_pdf(
        docs_dir / forbidden[2],
        [
            "第一页 公司概览\n成立日期 2020-01-01",
            "第二页 订单统计表\n区域 数量\n华北 42",
            "第三页 联系方式\n电话 010-12345678",
        ],
        width_pt=288.0,
        height_pt=144.0,
    )

    native_long_pages = [f"第{i}页 无关说明文本内容" for i in range(10)]
    native_long_pages[4] = "第五页 研发费用明细表\n项目 金额\n人员人工 1200"
    native_long_pages[5] = "研发费用明细表（续）\n折旧摊销 350\n合计 1550"
    create_synthetic_text_pdf(
        docs_dir / forbidden[3],
        native_long_pages,
        width_pt=288.0,
        height_pt=144.0,
    )

    create_synthetic_scanned_pdf(
        docs_dir / forbidden[4],
        [f"SCAN-{i}" for i in range(10)],
        width_pt=288.0,
        height_pt=144.0,
    )

    rows = [
        SyntheticQuestionRow(
            "001", forbidden[0], "extract", "照片代码是多少？", "照片表", "string"
        ),
        SyntheticQuestionRow(
            "002", forbidden[1], "extract", "WebP编号是多少？", "扫描表", "string"
        ),
        SyntheticQuestionRow(
            "003", forbidden[2], "extract", "订单统计表华北数量是多少？", "订单统计表", "number"
        ),
        SyntheticQuestionRow(
            "004",
            forbidden[3],
            "extract",
            "研发费用明细表中折旧摊销金额是多少？",
            "研发费用明细表",
            "number",
        ),
        SyntheticQuestionRow(
            "005",
            forbidden[4],
            "extract",
            "资产负债表负债合计是多少？",
            "资产负债表",
            "number",
        ),
    ]
    write_questions_workbook(dataset_dir / "tests.xlsx", rows)
    write_submission_template(
        dataset_dir / "submission_template.xlsx",
        ["001", "002", "003", "004", "005"],
    )

    def _page_json(page_idx: int, context: str, tables: list[dict[str, object]]) -> str:
        return json.dumps({"page_context_text": context, "tables": tables}, ensure_ascii=False)

    def _grid_dict(
        table_id: str,
        title: str,
        rows_data: list[list[str]],
    ) -> dict[str, object]:
        return {
            "table_id": table_id,
            "title": title,
            "row_count": len(rows_data),
            "col_count": len(rows_data[0]),
            "header_row_count": 1,
            "cells": [
                {"row": r, "col": c, "text": txt, "uncertain": False}
                for r, row in enumerate(rows_data)
                for c, txt in enumerate(row)
            ],
        }

    # Pre-compute expected document_keys by inspection? Wait: handler can infer doc by page/image!
    # Even simpler: map via stage1 prompts or unique page_index / dimensions, or read from run_meta?
    # Wait: let's track calls per (document_key, page_index) cleanly inside _handler!
    native_extracted_pages: list[int] = []
    scanned_extracted_pages: list[int] = []

    def _handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_TRIAGE:
            match = re.search(r"page_indices:\s*(\[[^\]]+\])", req.user_prompt)
            assert match is not None
            indices = json.loads(match.group(1))
            assert all((img.width, img.height) == (288, 144) for img in req.images)
            pages_out = []
            for idx in indices:
                if idx == 6:
                    pages_out.append(
                        {
                            "page_index": 6,
                            "summary": "资产负债表 资产部分",
                            "table_titles": ["资产负债表"],
                            "has_table": True,
                            "continues_to_next": True,
                        }
                    )
                elif idx == 7:
                    pages_out.append(
                        {
                            "page_index": 7,
                            "summary": "资产负债表（续） 负债合计",
                            "table_titles": ["资产负债表（续）"],
                            "has_table": True,
                            "continues_from_previous": True,
                        }
                    )
                else:
                    pages_out.append({"page_index": idx, "summary": "正文说明", "has_table": False})
            return TransportResponse(
                content=json.dumps({"pages": pages_out}, ensure_ascii=False),
                prompt_tokens=60,
                completion_tokens=30,
                total_tokens=90,
            )

        if req.model_role == ModelRole.VISION_EXTRACT:
            img = req.images[0]
            if (img.width, img.height) == (80, 160):
                content = _page_json(
                    0,
                    "照片",
                    [_grid_dict("t_jpg", "照片表", [["键", "值"], ["照片代码", "JPG001"]])],
                )
            elif (img.width, img.height) == (100, 200):
                content = _page_json(
                    0,
                    "WebP",
                    [_grid_dict("t_webp", "扫描表", [["键", "值"], ["WebP编号", "WP002"]])],
                )
            else:
                assert (img.width, img.height) == (1200, 600)
                m = re.search(r"page_index:\s*(\d+)", req.user_prompt)
                assert m is not None
                pidx = int(m.group(1))
                if pidx in (0, 1, 2):
                    short_tables = (
                        [
                            _grid_dict(
                                f"t_short_{pidx}",
                                "订单统计表",
                                [["区域", "数量"], ["华北", "42"]],
                            )
                        ]
                        if pidx == 1
                        else []
                    )
                    content = _page_json(pidx, f"短PDF第{pidx}页", short_tables)
                elif pidx == 4:
                    native_extracted_pages.append(pidx)
                    content = _page_json(
                        4,
                        "第五页 研发费用明细表",
                        [
                            _grid_dict(
                                "t_rd_4",
                                "研发费用明细表",
                                [["项目", "金额"], ["人员人工", "1200"]],
                            )
                        ],
                    )
                elif pidx == 5:
                    native_extracted_pages.append(pidx)
                    content = _page_json(
                        5,
                        "研发费用明细表（续）",
                        [
                            _grid_dict(
                                "t_rd_5",
                                "研发费用明细表（续）",
                                [["项目", "金额"], ["折旧摊销", "350"]],
                            )
                        ],
                    )
                elif pidx == 6:
                    scanned_extracted_pages.append(pidx)
                    content = _page_json(
                        6,
                        "资产负债表",
                        [
                            _grid_dict(
                                "t_bs_6",
                                "资产负债表",
                                [["科目", "金额"], ["资产合计", "9000"]],
                            )
                        ],
                    )
                elif pidx == 7:
                    scanned_extracted_pages.append(pidx)
                    content = _page_json(
                        7,
                        "资产负债表（续）",
                        [
                            _grid_dict(
                                "t_bs_7",
                                "资产负债表（续）",
                                [["科目", "金额"], ["负债合计", "4200"]],
                            )
                        ],
                    )
                else:
                    raise AssertionError(
                        f"Unexpected high-res extraction on irrelevant page {pidx}"
                    )
            return TransportResponse(
                content=content,
                prompt_tokens=100,
                completion_tokens=40,
                total_tokens=140,
            )

        assert req.model_role == ModelRole.TEXT_REASON
        assert req.question_id is not None
        if req.question_id in ("004", "005"):
            assert "CrossPageContinuation: true" in req.user_prompt
        if req.question_id == "004":
            assert "t_rd_4" in req.user_prompt and "t_rd_5" in req.user_prompt
        if req.question_id == "005":
            assert "t_bs_6" in req.user_prompt and "t_bs_7" in req.user_prompt

        answers = {
            "001": "JPG001",
            "002": "WP002",
            "003": "42",
            "004": "350",
            "005": "4200",
        }
        return TransportResponse(
            content=answers[req.question_id],
            prompt_tokens=60,
            completion_tokens=20,
            total_tokens=80,
        )

    work_dir = tmp_path / "work"
    out_xlsx = work_dir / "submissions" / "t3_submission.xlsx"
    transport = FakeModelTransport(handler=_handler)

    rc = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--pdf-triage-page-threshold",
            "8",
            "--pdf-render-dpi",
            "300",
            "--run-id",
            "t3_run_1",
            "--output",
            str(out_xlsx),
        ],
        transport=transport,
    )

    assert rc == 0
    # 1 JPG + 1 WebP + 3 short PDF pages + 2 native long PDF pages + 2 scanned long PDF pages = 9
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 9
    # Only the 10-page scanned PDF triggers vision_triage (3 batches: 4 + 4 + 2)
    assert transport.count_calls(ModelRole.VISION_TRIAGE) == 3
    assert transport.count_calls(ModelRole.TEXT_REASON) == 5
    assert sorted(native_extracted_pages) == [4, 5]
    assert sorted(scanned_extracted_pages) == [6, 7]

    # Source images were not mutated
    assert jpg_path.read_bytes() == jpg_bytes_before
    assert webp_path.read_bytes() == webp_bytes_before

    # Zero filename leaks in outbound requests or cache files
    transport.assert_no_filename_leak(forbidden)
    for cache_file in (work_dir / "cache").rglob("*"):
        if cache_file.is_file():
            assert not any(name in str(cache_file) for name in forbidden)
            if cache_file.suffix == ".json":
                text = cache_file.read_text(encoding="utf-8")
                assert not any(name in text for name in forbidden)

    # Verify Excel output
    wb = load_workbook(out_xlsx, data_only=False)
    try:
        ws = wb.active
        assert ws is not None
        assert [
            (ws.cell(r, 1).value, ws.cell(r, 2).value, ws.cell(r, 2).number_format)
            for r in range(1, ws.max_row + 1)
        ] == [
            ("id", "answer", "@"),
            ("001", "JPG001", "@"),
            ("002", "WP002", "@"),
            ("003", "42", "@"),
            ("004", "350", "@"),
            ("005", "4200", "@"),
        ]
    finally:
        wb.close()

    # Second run reuses Stage 1 & Triage caches -> 0 new VISION_EXTRACT / VISION_TRIAGE calls
    rc_2 = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--pdf-triage-page-threshold",
            "8",
            "--pdf-render-dpi",
            "300",
            "--run-id",
            "t3_run_2",
            "--output",
            str(work_dir / "submissions" / "t3_submission_2.xlsx"),
        ],
        transport=transport,
    )
    assert rc_2 == 0
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 9
    assert transport.count_calls(ModelRole.VISION_TRIAGE) == 3
    assert transport.count_calls(ModelRole.TEXT_REASON) == 10


def test_e2e_cli_stage2_routing_decimal_sandbox_fallback_and_structure_solver(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "ds_t4"
    docs_dir = dataset_dir / "docs"
    forbidden = [
        "secret_t4_clean.png",
        "secret_t4_uncertain.png",
        "secret_t4_cross_2p.pdf",
    ]
    create_synthetic_image(docs_dir / forbidden[0], width=320, height=180, label="T4-CLEAN")
    create_synthetic_image(docs_dir / forbidden[1], width=340, height=180, label="T4-UNC")
    create_synthetic_text_pdf(
        docs_dir / forbidden[2],
        ["第一页 资产负债表\n项目 金额\n货币资金 100", "资产负债表（续）\n项目 金额\n负债合计 50"],
        width_pt=288.0,
        height_pt=144.0,
    )

    rows = [
        SyntheticQuestionRow(
            "001", forbidden[0], "extract", "公司名称是什么？", "净值表", "string"
        ),
        SyntheticQuestionRow(
            "002", forbidden[0], "thinking", "一月和二月金额之和是多少？", "净值表", "number"
        ),
        SyntheticQuestionRow(
            "003",
            forbidden[0],
            "thinking",
            "三月金额占一月二月之和的百分比是多少？",
            "净值表",
            "number",
        ),
        SyntheticQuestionRow(
            "004", forbidden[0], "thinking", "三个月总金额是多少？", "净值表", "number"
        ),
        SyntheticQuestionRow(
            "005", forbidden[0], "structure", "净值表一共有多少行？", "净值表", "number"
        ),
        SyntheticQuestionRow(
            "006", forbidden[1], "structure", "模糊表一共有多少行？", "模糊表", "number"
        ),
        SyntheticQuestionRow(
            "007", forbidden[2], "structure", "资产负债表总共有多少行？", "资产负债表", "number"
        ),
    ]
    write_questions_workbook(dataset_dir / "tests.xlsx", rows)
    write_submission_template(
        dataset_dir / "submission_template.xlsx",
        ["001", "002", "003", "004", "005", "006", "007"],
    )

    def _cells(
        rows_data: list[list[str]],
        *,
        uncertain_at: tuple[int, int] | None = None,
    ) -> list[dict[str, object]]:
        return [
            {
                "row": r,
                "col": c,
                "text": txt,
                "uncertain": uncertain_at == (r, c),
            }
            for r, row in enumerate(rows_data)
            for c, txt in enumerate(row)
        ]

    clean_stage1 = json.dumps(
        {
            "page_context_text": "基金净值报告",
            "tables": [
                {
                    "table_id": "t_clean",
                    "title": "净值表",
                    "row_count": 5,
                    "col_count": 2,
                    "header_row_count": 2,
                    "cells": _cells(
                        [
                            ["公司", "上海示例基金"],
                            ["月份", "金额"],
                            ["一月", "0.1"],
                            ["二月", "0.2"],
                            ["三月", "0.6"],
                        ]
                    ),
                }
            ],
        },
        ensure_ascii=False,
    )
    uncertain_stage1 = json.dumps(
        {
            "page_context_text": "模糊扫描件",
            "tables": [
                {
                    "table_id": "t_unc",
                    "title": "模糊表",
                    "row_count": 3,
                    "col_count": 2,
                    "header_row_count": 1,
                    "cells": _cells(
                        [["项目", "值"], ["A", "1"], ["B", "2"]],
                        uncertain_at=(2, 1),
                    ),
                }
            ],
        },
        ensure_ascii=False,
    )
    pdf_p0_stage1 = json.dumps(
        {
            "page_context_text": "资产负债表",
            "tables": [
                {
                    "table_id": "t_pdf_0",
                    "title": "资产负债表",
                    "row_count": 2,
                    "col_count": 2,
                    "header_row_count": 1,
                    "cells": _cells([["项目", "金额"], ["货币资金", "100"]]),
                }
            ],
        },
        ensure_ascii=False,
    )
    pdf_p1_stage1 = json.dumps(
        {
            "page_context_text": "资产负债表（续）",
            "tables": [
                {
                    "table_id": "t_pdf_1",
                    "title": "资产负债表（续）",
                    "row_count": 2,
                    "col_count": 2,
                    "header_row_count": 1,
                    "cells": _cells([["项目", "金额"], ["负债合计", "50"]]),
                }
            ],
        },
        ensure_ascii=False,
    )

    q3_attempts = 0
    q4_attempts = 0

    def _handler(req: TransportRequest) -> TransportResponse:
        nonlocal q3_attempts, q4_attempts
        if req.model_role == ModelRole.VISION_EXTRACT:
            img = req.images[0]
            if (img.width, img.height) == (1200, 600):
                m = re.search(r"page_index:\s*(\d+)", req.user_prompt)
                assert m is not None
                pidx = int(m.group(1))
                return TransportResponse(content=pdf_p0_stage1 if pidx == 0 else pdf_p1_stage1)
            if (img.width, img.height) == (320, 180):
                return TransportResponse(content=clean_stage1)
            return TransportResponse(content=uncertain_stage1)

        if req.model_role == ModelRole.VISION_VERIFY:
            if req.question_id == "006":
                assert len(req.images) == 1
                return TransportResponse(content="4")
            if req.question_id == "007":
                assert len(req.images) == 2
                return TransportResponse(content="3")
            raise AssertionError(f"Unexpected VISION_VERIFY question: {req.question_id}")

        assert req.model_role == ModelRole.TEXT_REASON
        if req.question_id == "001":
            return TransportResponse(content="上海示例基金")
        if req.question_id == "002":
            return TransportResponse(
                content=(
                    "```python\n"
                    "from decimal import Decimal\n"
                    "RESULT = Decimal('0.1') + Decimal('0.2')\n"
                    "```"
                )
            )
        if req.question_id == "003":
            q3_attempts += 1
            if q3_attempts == 1:
                assert req.stage == "stage2_thinking_codegen"
                return TransportResponse(content="import os\nRESULT = 200")
            assert req.stage == "stage2_thinking_codegen_repair"
            assert "ast_rejected" in req.user_prompt
            return TransportResponse(
                content=(
                    "from decimal import Decimal\n"
                    "RESULT = (Decimal('0.6') / (Decimal('0.1') + Decimal('0.2'))) * Decimal('100')"
                )
            )
        if req.question_id == "004":
            q4_attempts += 1
            if req.stage == "stage2_thinking_codegen":
                return TransportResponse(content="import subprocess\nRESULT = 1")
            if req.stage == "stage2_thinking_codegen_repair":
                return TransportResponse(content="RESULT = eval('1 + 1')")
            assert req.stage == "stage2_thinking_fallback"
            return TransportResponse(content="0.9")
        raise AssertionError(f"Unexpected TEXT_REASON request: {req}")

    work_dir = tmp_path / "work"
    out_xlsx = work_dir / "submissions" / "t4_submission.xlsx"
    transport = FakeModelTransport(handler=_handler)

    rc = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t4_run_1",
            "--output",
            str(out_xlsx),
        ],
        transport=transport,
    )

    assert rc == 0
    transport.assert_no_filename_leak(forbidden)
    assert transport.count_calls(ModelRole.VISION_VERIFY) == 2

    results_data = json.loads(
        (work_dir / "runs" / "t4_run_1" / "results.json").read_text(encoding="utf-8")
    )
    assert results_data["001"]["solver_path"] == "extract"
    assert results_data["002"]["solver_path"] == "thinking_python"
    assert results_data["002"]["python_retry_count"] == 0
    assert results_data["003"]["solver_path"] == "thinking_python"
    assert results_data["003"]["python_retry_count"] == 1
    assert "sandbox_repaired" in results_data["003"]["confidence"]["reasons"]
    assert results_data["004"]["solver_path"] == "fallback_no_python"
    assert results_data["004"]["fallback_no_python"] is True
    assert results_data["004"]["python_retry_count"] == 1
    assert "sandbox_fallback" in results_data["004"]["confidence"]["reasons"]
    assert results_data["004"]["confidence"]["level"] == "low"
    assert results_data["005"]["solver_path"] == "structure_deterministic"
    assert results_data["005"]["vision_verified"] is False
    assert results_data["006"]["solver_path"] == "structure_vision_verify"
    assert results_data["006"]["vision_verified"] is True
    assert results_data["007"]["solver_path"] == "structure_vision_verify"
    assert results_data["007"]["vision_verified"] is True

    run_meta = json.loads(
        (work_dir / "runs" / "t4_run_1" / "run_meta.json").read_text(encoding="utf-8")
    )
    assert run_meta["stage2_summary"]["fallback_no_python_count"] == 1
    assert run_meta["stage2_summary"]["fallback_no_python_ids"] == ["004"]
    assert run_meta["stage2_summary"]["vision_verified_count"] == 2

    wb = load_workbook(out_xlsx, data_only=False)
    try:
        ws = wb.active
        assert ws is not None
        assert [
            (ws.cell(r, 1).value, ws.cell(r, 2).value, ws.cell(r, 2).number_format)
            for r in range(1, ws.max_row + 1)
        ] == [
            ("id", "answer", "@"),
            ("001", "上海示例基金", "@"),
            ("002", "0.3", "@"),
            ("003", "200", "@"),
            ("004", "0.9", "@"),
            ("005", "5", "@"),
            ("006", "4", "@"),
            ("007", "3", "@"),
        ]
    finally:
        wb.close()


def test_e2e_cli_staged_stage1_then_stage2_with_long_scanned_pdf(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "ds_t5_staged"
    docs_dir = dataset_dir / "docs"
    forbidden = ["secret_img_t5.png", "secret_scanned_10p_t5.pdf"]
    create_synthetic_image(docs_dir / forbidden[0], label="IMG-T5")
    create_synthetic_scanned_pdf(docs_dir / forbidden[1], [f"SCAN-{i}" for i in range(10)])

    rows = [
        SyntheticQuestionRow("001", forbidden[0], "extract", "代码是多少？", "信息表", "string"),
        SyntheticQuestionRow(
            "002", forbidden[1], "extract", "资产合计是多少？", "资产表", "number"
        ),
    ]
    write_questions_workbook(dataset_dir / "tests.xlsx", rows)
    write_submission_template(dataset_dir / "submission_template.xlsx", ["001", "002"])

    def _stage1_handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_TRIAGE:
            match = re.search(r"page_indices:\s*(\[[^\]]+\])", req.user_prompt)
            assert match is not None
            indices = json.loads(match.group(1))
            pages = [
                {
                    "page_index": idx,
                    "summary": "资产表" if idx == 4 else "无关页",
                    "table_titles": ["资产表"] if idx == 4 else [],
                    "has_table": idx == 4,
                }
                for idx in indices
            ]
            return TransportResponse(
                content=json.dumps({"pages": pages}, ensure_ascii=False),
                prompt_tokens=60,
                completion_tokens=20,
            )
        assert req.model_role == ModelRole.VISION_EXTRACT
        return TransportResponse(
            content=json.dumps(
                {
                    "page_context_text": "资产表",
                    "tables": [
                        {
                            "table_id": "t1",
                            "title": "信息表",
                            "row_count": 2,
                            "col_count": 2,
                            "header_row_count": 1,
                            "cells": [
                                {"row": 0, "col": 0, "text": "键", "uncertain": False},
                                {"row": 0, "col": 1, "text": "值", "uncertain": False},
                                {"row": 1, "col": 0, "text": "代码", "uncertain": False},
                                {"row": 1, "col": 1, "text": "00888", "uncertain": False},
                            ],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            prompt_tokens=100,
            completion_tokens=40,
        )

    work_dir = tmp_path / "work"
    t1 = FakeModelTransport(handler=_stage1_handler)
    rc1 = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t5_stage1",
            "--stage",
            "stage1",
        ],
        transport=t1,
    )
    assert rc1 == EXIT_OK
    assert t1.count_calls(ModelRole.TEXT_REASON) == 0
    assert t1.count_calls(ModelRole.VISION_EXTRACT) == 2
    assert t1.count_calls(ModelRole.VISION_TRIAGE) == 3
    t1.assert_no_filename_leak(forbidden)

    out_xlsx = work_dir / "submissions" / "t5_staged.xlsx"
    t2 = FakeModelTransport(question_responses={"001": "00888", "002": "500.00"})
    rc2 = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t5_stage2",
            "--stage",
            "stage2",
            "--output",
            str(out_xlsx),
        ],
        transport=t2,
    )
    assert rc2 == EXIT_OK
    assert t2.count_calls(ModelRole.VISION_EXTRACT) == 0
    assert t2.count_calls(ModelRole.VISION_TRIAGE) == 0
    assert t2.count_calls(ModelRole.TEXT_REASON) == 2
    t2.assert_no_filename_leak(forbidden)

    wb = load_workbook(out_xlsx, data_only=False)
    try:
        ws = wb.active
        assert ws is not None
        assert [
            (ws.cell(r, 1).value, ws.cell(r, 2).value, ws.cell(r, 2).number_format)
            for r in range(1, ws.max_row + 1)
        ] == [
            ("id", "answer", "@"),
            ("001", "00888", "@"),
            ("002", "500", "@"),
        ]
    finally:
        wb.close()


@pytest.mark.parametrize("bad_documents", [2, 1, 0])
def test_staged_cli_reports_document_and_question_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_documents: int,
) -> None:
    dataset, filenames = _build_synthetic_dataset(tmp_path)
    work = tmp_path / "work"
    args = [
        "run", "--dataset-dir", str(dataset), "--documents-dir", "docs", "--work-dir", str(work),
    ]
    transport = _make_fake_transport()
    for index, name in enumerate(filenames[:bad_documents]):
        # Keep distinct document hashes when both documents are unreadable.
        (dataset / "docs" / name).write_bytes(f"broken PNG {index}".encode())

    expected_code = EXIT_ERROR if bad_documents else EXIT_OK
    assert main([*args, "--stage", "stage1", "--run-id", "cache"], transport=transport) == (
        expected_code
    )
    stage1_out = capsys.readouterr().out
    assert f"Stage 1 documents: {2 - bad_documents} cached, {bad_documents} failed" in stage1_out
    meta = json.loads((work / "runs" / "cache" / "run_meta.json").read_text())
    assert len(meta.get("stage1_errors", {})) == bad_documents

    # Restore valid, uncached inputs so Stage 2 exercises cache misses.
    for name in filenames[:bad_documents]:
        create_synthetic_image(dataset / "docs" / name, label=name[:8])
    code = main(
        [*args, "--stage", "stage2", "--run-id", "answers", "--no-export"], transport=transport,
    )
    assert code == expected_code
    failed = bad_documents * 2
    assert f"{4 - failed}/4 ok, {failed} failed" in capsys.readouterr().out
    run_dir = work / "runs" / "answers"
    assert (run_dir / "checkpoints.jsonl").is_file()
    report = json.loads((run_dir / "health_report.json").read_text())
    assert (report["completed_count"], report["failed_count"]) == (4 - failed, failed)


def test_cli_stage1_interruption_returns_130(tmp_path: Path) -> None:
    dataset, _ = _build_synthetic_dataset(tmp_path)

    def interrupt(request: TransportRequest) -> TransportResponse:
        raise KeyboardInterrupt

    rc = main([
        "run", "--stage", "stage1", "--dataset-dir", str(dataset), "--documents-dir", "docs",
        "--work-dir", str(tmp_path / "work"), "--max-concurrency", "1",
    ], transport=FakeModelTransport(handler=interrupt))
    assert rc == 130


def test_e2e_cli_stage2_without_cache_fails_without_vision_calls(tmp_path: Path) -> None:
    dataset_dir, _ = _build_synthetic_dataset(tmp_path)
    work_dir = tmp_path / "work"
    transport = _make_fake_transport()

    rc = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t5_uncached_s2",
            "--stage",
            "stage2",
        ],
        transport=transport,
    )
    assert rc == EXIT_ERROR
    assert transport.count_calls() == 0


def test_e2e_cli_budget_halt_and_resume_zero_duplicate_calls(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_dir, forbidden = _build_synthetic_dataset(tmp_path)
    work_dir = tmp_path / "work"
    out_xlsx = work_dir / "submissions" / "resumed_final.xlsx"
    transport = _make_fake_transport()

    # 2 docs + 2 questions = 4 calls -> stops cleanly before 003 and 004
    rc1 = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t5_budget_cli",
            "--max-calls",
            "4",
            "--max-concurrency",
            "1",
            "--output",
            str(out_xlsx),
        ],
        transport=transport,
    )
    assert rc1 == EXIT_BUDGET_EXCEEDED
    assert not out_xlsx.exists()
    out_text = capsys.readouterr().out
    assert "--resume" in out_text
    assert transport.count_calls() == 4

    rc2 = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t5_budget_cli",
            "--resume",
            "--max-concurrency",
            "2",
            "--output",
            str(out_xlsx),
        ],
        transport=transport,
    )
    assert rc2 == EXIT_OK
    assert out_xlsx.exists()
    # Zero duplicate calls: total 2 vision + 4 text = 6 calls across both invocations
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 2
    assert transport.count_calls(ModelRole.TEXT_REASON) == 4
    transport.assert_no_filename_leak(forbidden)


def test_e2e_cli_invalid_resume_returns_error(tmp_path: Path) -> None:
    dataset_dir, _ = _build_synthetic_dataset(tmp_path)
    work_dir = tmp_path / "work"
    transport = _make_fake_transport()

    rc_no_id = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--resume",
        ],
        transport=transport,
    )
    assert rc_no_id == EXIT_ERROR

    rc_missing = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "does_not_exist",
            "--resume",
        ],
        transport=transport,
    )
    assert rc_missing == EXIT_ERROR


def test_e2e_cli_auto_generates_health_report_for_full_subset_budget_and_stage1_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_dir, forbidden = _build_synthetic_dataset(tmp_path)
    work_dir = tmp_path / "work"
    out_xlsx = work_dir / "submissions" / "t6_full.xlsx"
    transport = _make_fake_transport()

    # 1. Full run auto-generates JSON + Markdown Health Reports
    rc_full = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t6_full",
            "--output",
            str(out_xlsx),
        ],
        transport=transport,
    )
    assert rc_full == EXIT_OK
    full_json_path = work_dir / "runs" / "t6_full" / "health_report.json"
    full_md_path = work_dir / "runs" / "t6_full" / "health_report.md"
    assert full_json_path.is_file()
    assert full_md_path.is_file()

    full_report = json.loads(full_json_path.read_text(encoding="utf-8"))
    assert full_report["run_id"] == "t6_full"
    assert full_report["total_questions"] == 4
    assert full_report["completed_count"] == 4
    assert full_report["completion_rate"] == 1.0
    assert full_report["normalization_warning_count"] == 1
    assert full_report["format_validity"]["string"]["valid"] == 3
    assert full_report["format_validity"]["json"]["valid"] == 1
    assert full_report["strict_json_validity"]["pass_rate"] == 1.0
    assert full_report["token_usage"]["total_calls"] == 6
    assert full_report["local_rerecognition"]["enabled"] is False
    assert full_report["subtotal_check"]["enabled"] is True
    assert full_report["subtotal_check"]["checked_count"] == 0
    assert full_report["subtotal_check"]["pass_rate"] is None
    full_md = full_md_path.read_text(encoding="utf-8")
    for fname in forbidden:
        assert fname not in full_json_path.read_text(encoding="utf-8")
        assert fname not in full_md

    # 2. Subset --ids run (even when strict gate blocks export) still generates Health Reports
    rc_subset = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--ids",
            "001,004",
            "--run-id",
            "t6_subset",
            "--output",
            str(work_dir / "submissions" / "t6_subset.xlsx"),
        ],
        transport=transport,
    )
    assert rc_subset == EXIT_ERROR
    sub_json_path = work_dir / "runs" / "t6_subset" / "health_report.json"
    sub_md_path = work_dir / "runs" / "t6_subset" / "health_report.md"
    assert sub_json_path.is_file()
    assert sub_md_path.is_file()
    sub_report = json.loads(sub_json_path.read_text(encoding="utf-8"))
    assert sub_report["is_subset"] is True
    assert sub_report["total_questions"] == 2
    assert sub_report["completed_count"] == 2

    # 3. Budget-halted run auto-generates Health Reports with pending questions
    rc_budget = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t6_budget",
            "--max-calls",
            "1",
            "--max-concurrency",
            "1",
        ],
        transport=transport,
    )
    assert rc_budget == EXIT_BUDGET_EXCEEDED
    budget_report = json.loads(
        (work_dir / "runs" / "t6_budget" / "health_report.json").read_text(encoding="utf-8")
    )
    assert budget_report["status"] == "budget_exceeded"
    assert budget_report["completed_count"] == 1
    assert budget_report["pending_count"] == 3
    assert (work_dir / "runs" / "t6_budget" / "health_report.md").is_file()

    # 4. Stage1-only run auto-generates Health Reports
    rc_s1 = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t6_stage1",
            "--stage",
            "stage1",
        ],
        transport=transport,
    )
    assert rc_s1 == EXIT_OK
    assert (work_dir / "runs" / "t6_stage1" / "health_report.json").is_file()
    assert (work_dir / "runs" / "t6_stage1" / "health_report.md").is_file()

    # 5. Standalone `ttr report` regenerates both files (including custom output paths)
    capsys.readouterr()
    custom_json = tmp_path / "custom_report.json"
    custom_md = tmp_path / "custom_report.md"
    rc_rep = main(
        [
            "report",
            "t6_full",
            "--work-dir",
            str(work_dir),
            "--output-json",
            str(custom_json),
            "--output-md",
            str(custom_md),
        ]
    )
    assert rc_rep == EXIT_OK
    assert custom_json.is_file()
    assert custom_md.is_file()
    rep_stdout = capsys.readouterr().out
    assert "t6_full" in rep_stdout
    for fname in forbidden:
        assert fname not in rep_stdout


def test_e2e_cli_compare_runs_outputs_markdown_and_json_without_filename_leaks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_dir, forbidden = _build_synthetic_dataset(tmp_path)
    work_dir = tmp_path / "work"

    stage1_payload = _make_fake_transport().role_responses[ModelRole.VISION_EXTRACT]
    transport_a = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: stage1_payload},
        question_responses={
            "001": " 00123 ",
            "002": "2024-03-01",
            "003": "12345678901234567890",
            "004": "{broken json",
        },
    )
    rc_a = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "cmp_a",
            "--no-export",
        ],
        transport=transport_a,
    )
    assert rc_a == EXIT_OK

    transport_b = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: stage1_payload},
        question_responses={
            "001": "00123",
            "002": "2024-03-02",
            "003": "12345678901234567890",
            "004": '{"north":200}',
        },
    )
    rc_b = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "cmp_b",
            "--no-export",
        ],
        transport=transport_b,
    )
    assert rc_b == EXIT_OK

    # Compare in Markdown
    capsys.readouterr()
    cmp_md_out = work_dir / "compare_a_b.md"
    rc_cmp_md = main(
        [
            "compare",
            "cmp_a",
            "cmp_b",
            "--work-dir",
            str(work_dir),
            "--output",
            str(cmp_md_out),
        ]
    )
    assert rc_cmp_md == EXIT_OK
    md_stdout = capsys.readouterr().out
    assert cmp_md_out.is_file()
    assert "cmp_a" in md_stdout and "cmp_b" in md_stdout
    assert "answer_changed" in md_stdout
    assert "fixed" in md_stdout
    for fname in forbidden:
        assert fname not in md_stdout
        assert fname not in cmp_md_out.read_text(encoding="utf-8")

    # Compare in JSON
    cmp_json_out = work_dir / "compare_a_b.json"
    rc_cmp_json = main(
        [
            "compare",
            "cmp_a",
            "cmp_b",
            "--work-dir",
            str(work_dir),
            "--format",
            "json",
            "--output",
            str(cmp_json_out),
        ]
    )
    assert rc_cmp_json == EXIT_OK
    capsys.readouterr()
    cmp_payload = json.loads(cmp_json_out.read_text(encoding="utf-8"))
    assert cmp_payload["completed_count"]["run_a"] == 3
    assert cmp_payload["completed_count"]["run_b"] == 4
    assert cmp_payload["completed_count"]["delta"] == 1
    assert cmp_payload["summary"]["unchanged"] == 2
    assert cmp_payload["summary"]["answer_changed"] == 1
    assert cmp_payload["summary"]["fixed"] == 1
    assert [d["question_id"] for d in cmp_payload["diffs"]] == ["002", "004"]
    for fname in forbidden:
        assert fname not in cmp_json_out.read_text(encoding="utf-8")


def test_e2e_cli_quality_routing_and_table_region_cropping_with_cache_isolation(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "ds_t7"
    docs_dir = dataset_dir / "docs"
    forbidden = [
        "secret_rotated_90.png",
        "secret_lowres_scan.png",
        "secret_noisy_header_footer.png",
        "secret_clean_highres.png",
        "secret_skewed_shadowed_scan.png",
    ]

    rot_spec = create_synthetic_table_page(
        docs_dir / forbidden[0],
        width=1200,
        height=900,
        table_rect=(120, 180, 1080, 720),
        rows=5,
        cols=4,
        header_text="ROTATED REPORT",
        rotate_cw_degrees=90,
    )
    lowres_spec = create_synthetic_table_page(
        docs_dir / forbidden[1],
        width=520,
        height=360,
        table_rect=(50, 70, 470, 300),
        rows=4,
        cols=3,
        font_size=12,
    )
    noisy_spec = create_synthetic_table_page(
        docs_dir / forbidden[2],
        width=1200,
        height=1000,
        table_rect=(150, 260, 1050, 740),
        rows=5,
        cols=4,
        header_text="CONFIDENTIAL HEADER",
        body_lines=("Introductory prose above the table.",),
        footer_text="Page 1 Footer",
    )
    clean_spec = create_synthetic_table_page(
        docs_dir / forbidden[3],
        width=1400,
        height=1000,
        table_rect=(140, 180, 1260, 820),
        rows=6,
        cols=4,
    )
    skew_shadow_spec = create_synthetic_table_page(
        docs_dir / forbidden[4],
        width=1200,
        height=960,
        table_rect=(140, 200, 1060, 760),
        rows=5,
        cols=4,
        skew_degrees=4.5,
        low_contrast_range=(120, 195),
        shadow_strength=0.45,
    )
    raw_bytes_before = {name: (docs_dir / name).read_bytes() for name in forbidden}

    rows = [
        SyntheticQuestionRow(
            "001", forbidden[0], "extract", "旋转表金额是多少？", "T1", "number"
        ),
        SyntheticQuestionRow(
            "002", forbidden[1], "extract", "低清表数值是多少？", "T1", "number"
        ),
        SyntheticQuestionRow(
            "003", forbidden[2], "extract", "带页眉表代码是什么？", "T1", "string"
        ),
        SyntheticQuestionRow(
            "004", forbidden[3], "extract", "高清表日期是什么？", "T1", "string"
        ),
        SyntheticQuestionRow(
            "005", forbidden[4], "extract", "倾斜阴影表数值是多少？", "T1", "number"
        ),
    ]
    write_questions_workbook(dataset_dir / "tests.xlsx", rows)
    write_submission_template(
        dataset_dir / "submission_template.xlsx", ["001", "002", "003", "004", "005"]
    )

    def _handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            payload = json.dumps(
                {
                    "page_context_text": "提取表上下文",
                    "tables": [
                        {
                            "table_id": "t1",
                            "title": "T1明细",
                            "row_count": 2,
                            "col_count": 2,
                            "header_row_count": 1,
                            "cells": [
                                {"row": 0, "col": 0, "text": "字段", "bbox": [16, 16, 120, 48]},
                                {"row": 0, "col": 1, "text": "值", "bbox": [120, 16, 220, 48]},
                                {"row": 1, "col": 0, "text": "项目", "bbox": [16, 48, 120, 80]},
                                {"row": 1, "col": 1, "text": "888", "bbox": [120, 48, 220, 80]},
                            ],
                        }
                    ],
                },
                ensure_ascii=False,
            )
            return TransportResponse(
                content=payload, prompt_tokens=100, completion_tokens=40, total_tokens=140
            )
        answers = {
            "001": "1250",
            "002": "350",
            "003": "00789",
            "004": "2024-06-30",
            "005": "920",
        }
        assert req.question_id is not None
        return TransportResponse(
            content=answers[req.question_id],
            prompt_tokens=60,
            completion_tokens=20,
            total_tokens=80,
        )

    work_dir = tmp_path / "work"
    out_xlsx = work_dir / "submissions" / "t7_enhanced.xlsx"
    transport = FakeModelTransport(handler=_handler)

    rc = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t7_enhanced",
            "--image-enhancement",
            "--table-region-crop",
            "--output",
            str(out_xlsx),
        ],
        transport=transport,
    )
    assert rc == EXIT_OK
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 5
    assert transport.count_calls(ModelRole.TEXT_REASON) == 5
    transport.assert_no_filename_leak(forbidden)

    run_meta = json.loads((work_dir / "runs" / "t7_enhanced" / "run_meta.json").read_text("utf-8"))
    assert run_meta["stage1_options"]["enable_image_enhancement"] is True
    assert run_meta["stage1_options"]["enable_table_region_crop"] is True
    doc_registry = run_meta["document_registry"]
    key_by_name = {info["file_name"]: key for key, info in doc_registry.items()}
    vision_by_key = {
        req.document_key: req.images[0]
        for req in transport.requests
        if req.model_role == ModelRole.VISION_EXTRACT and req.document_key is not None
    }

    # Verify rotated doc became upright landscape and cropped smaller than full page
    rot_sent = vision_by_key[key_by_name[forbidden[0]]]
    assert rot_sent.width > rot_sent.height
    assert rot_sent.width < 1200 and rot_sent.height < 900

    # Verify low-res doc was 2x upscaled (~1040x720) then cropped around table (~864x484)
    lowres_sent = vision_by_key[key_by_name[forbidden[1]]]
    assert lowres_sent.width > (lowres_spec.width)
    assert lowres_sent.width < 1040 and lowres_sent.height < 720

    # Verify noisy header/footer doc was cropped to exclude header/footer
    noisy_sent = vision_by_key[key_by_name[forbidden[2]]]
    assert noisy_sent.width < noisy_spec.width and noisy_sent.height < noisy_spec.height

    # Verify clean highres doc was cropped without over-enhancement
    clean_sent = vision_by_key[key_by_name[forbidden[3]]]
    assert clean_sent.width < clean_spec.width and clean_sent.height < clean_spec.height

    # Verify skewed+shadowed doc was cropped smaller than skewed input
    skew_sent = vision_by_key[key_by_name[forbidden[4]]]
    assert skew_sent.width < skew_shadow_spec.width and skew_sent.height < skew_shadow_spec.height

    # Verify cached v2.0 PageArtifacts record preprocessing, TableRegions, and mapped bboxes
    artifact_files = list((work_dir / "cache" / "page_artifacts").glob("*.json"))
    assert len(artifact_files) == 5
    artifacts_by_key = {}
    for af in artifact_files:
        raw_txt = af.read_text(encoding="utf-8")
        for fname in forbidden:
            assert fname not in raw_txt
        parsed = json.loads(raw_txt)
        artifacts_by_key[parsed["document_key"]] = parsed

    clean_art = artifacts_by_key[key_by_name[forbidden[3]]]
    assert clean_art["stage_version"] == "2.0"
    assert clean_art["preprocessing"]["operations_applied"] == []
    assert len(clean_art["table_regions"]) == 1

    lowres_art = artifacts_by_key[key_by_name[forbidden[1]]]
    assert lowres_art["preprocessing"]["scale_factor"] == 2.0
    assert lowres_art["preprocessing"]["quality_metrics"]["is_low_resolution"] is True

    rot_art = artifacts_by_key[key_by_name[forbidden[0]]]
    assert rot_art["preprocessing"]["rotation_cw_degrees"] == 270
    rot_orig_bbox = rot_art["table_regions"][0]["original_page_bbox"]
    assert rot_orig_bbox[0] <= rot_spec.original_table_rects[0][0] + 1.0
    assert rot_orig_bbox[2] >= rot_spec.original_table_rects[0][2] - 1.0
    rot_cell_bbox = rot_art["tables"][0]["cells"][0]["bbox"]
    assert rot_orig_bbox[0] <= rot_cell_bbox[0] < rot_cell_bbox[2] <= rot_orig_bbox[2]
    assert rot_orig_bbox[1] <= rot_cell_bbox[1] < rot_cell_bbox[3] <= rot_orig_bbox[3]

    skew_art = artifacts_by_key[key_by_name[forbidden[4]]]
    assert abs(skew_art["preprocessing"]["deskew_angle_degrees"] - (-4.5)) <= 0.8
    assert skew_art["preprocessing"]["shadow_removal_applied"] is True
    assert skew_art["preprocessing"]["clahe_applied"] is True

    # Verify original source images were never modified
    for fname, before_bytes in raw_bytes_before.items():
        assert (docs_dir / fname).read_bytes() == before_bytes

    # Verify Excel output uses @ pure text cells
    wb = load_workbook(out_xlsx, data_only=False)
    try:
        ws = wb.active
        assert ws is not None
        assert [
            (ws.cell(r, 1).value, ws.cell(r, 2).value, ws.cell(r, 2).number_format)
            for r in range(1, ws.max_row + 1)
        ] == [
            ("id", "answer", "@"),
            ("001", "1250", "@"),
            ("002", "350", "@"),
            ("003", "00789", "@"),
            ("004", "2024-06-30", "@"),
            ("005", "920", "@"),
        ]
    finally:
        wb.close()

    # Running baseline (--no-image-enhancement --no-table-region-crop) must NOT hit v2.0 cache
    rc_base = main(
        [
            "run",
            "--dataset-dir",
            str(dataset_dir),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work_dir),
            "--run-id",
            "t7_baseline",
            "--no-image-enhancement",
            "--no-table-region-crop",
            "--no-export",
        ],
        transport=transport,
    )
    assert rc_base == EXIT_OK
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 10
    assert len(list((work_dir / "cache" / "page_artifacts").glob("*.json"))) == 10


@pytest.mark.parametrize(
    ("misread", "disable_crops"), [(True, False), (False, False), (True, True)]
)
def test_subtotal_repair_recomputes_answers_and_reports_per_table(
    tmp_path: Path,
    misread: bool,
    disable_crops: bool,
) -> None:
    dataset = tmp_path / "dataset"
    create_synthetic_image(dataset / "docs" / "monthly.png")
    rows = [
        SyntheticQuestionRow("q1", "monthly.png", "extract", "A January?", None, "number"),
        SyntheticQuestionRow("q2", "monthly.png", "thinking", "Double A January?", None, "number"),
    ]
    write_questions_workbook(dataset / "tests.xlsx", rows)
    write_submission_template(dataset / "submission_template.xlsx", [r.id for r in rows])
    table = synthetic_grid(
        [
            ["Item", "January", "February", "Total"],
            ["A", "19" if misread else "10", "20", "30"],
            ["B", "30", "40", "70"],
            ["合计", "40", "60", "100"],
        ]
    )

    def handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            content = json.dumps({"tables": [table.model_dump()]})
        elif req.model_role == ModelRole.VISION_VERIFY:
            content = '{"text": "10", "uncertain": false}'
        elif req.question_id == "q2":
            content = "RESULT = Decimal(TABLES[0]['cells'][5]['text']) * 2"
            content = "from decimal import Decimal\n" + content
        else:
            payload = json.loads(req.user_prompt.split("TablesJSON: ")[1])
            content = payload[0]["cells"][5]["text"]
        return TransportResponse(
            content=content, prompt_tokens=1, completion_tokens=1, total_tokens=2
        )

    transport = FakeModelTransport(handler=handler)
    work = tmp_path / "work"
    output = tmp_path / "submission.xlsx"
    rc = main(
        [
            "run",
            "--dataset-dir",
            str(dataset),
            "--documents-dir",
            "docs",
            "--work-dir",
            str(work),
            "--run-id",
            "subtotal",
            *(["--no-local-rerecognition"] if disable_crops else []),
            "--output",
            str(output),
        ],
        transport=transport,
    )
    assert rc == EXIT_OK
    wb = load_workbook(output)
    repaired = misread and not disable_crops
    balanced = not misread or repaired
    expected = [("q1", "10"), ("q2", "20")] if balanced else [("q1", "19"), ("q2", "38")]
    assert list(wb.active.values)[1:] == expected
    wb.close()
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 1
    assert transport.count_calls(ModelRole.VISION_VERIFY) == (2 if repaired else 0)
    report_dir = work / "runs" / "subtotal"
    metrics = json.loads((report_dir / "health_report.json").read_text())["subtotal_check"]
    assert metrics["checked_count"] == 1
    assert metrics["initial_pass_rate"] == (0.0 if misread else 1.0)
    assert metrics["repaired_count"] == int(repaired)
    assert metrics["pass_rate"] == float(balanced)
    markdown = (report_dir / "health_report.md").read_text()
    assert f"| Subtotal Repairs | enabled | {int(repaired)} tables |" in markdown
    assert f"| Row/Col Subtotal Check | enabled | {int(balanced)}/1 passed |" in markdown
