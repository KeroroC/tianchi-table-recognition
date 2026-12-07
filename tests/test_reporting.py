"""Unit tests for automated Health Report generation and cross-Run comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tianchi_table_recognition.models import (
    AnswerFormat,
    ModelRole,
    NormalizationWarning,
    QuestionResult,
    QuestionType,
    RunStage,
    RunStatus,
    SolverPath,
    TableSubtotalOutcome,
)
from tianchi_table_recognition.reporting import (
    AnswerChangeKind,
    build_health_report,
    compare_runs,
    render_comparison_markdown,
    render_health_report_markdown,
    resolve_run_store,
    write_health_reports,
)
from tianchi_table_recognition.run_store import RunStore


def _seed_run(
    run_dir: Path,
    *,
    run_id: str,
    results: list[QuestionResult],
    meta_overrides: dict[str, Any] | None = None,
    ledger_entries: list[dict[str, Any]] | None = None,
    trailing_garbage_ledger: bool = False,
) -> RunStore:
    store = RunStore(run_dir)
    meta: dict[str, Any] = {
        "run_id": run_id,
        "status": RunStatus.COMPLETED.value,
        "stage": RunStage.ALL.value,
        "selected_ids": None,
        "question_count": len(results),
        "budget_exceeded_reason": None,
        "pending_question_ids": [],
        "normalization_warnings": [],
        "document_registry": {
            "doc_alpha1111111111": {
                "document_hash": "alpha",
                "file_name": "SECRET_FINANCIAL_REPORT_2024.pdf",
                "media_type": "application/pdf",
            },
            "doc_beta22222222222": {
                "document_hash": "beta",
                "file_name": "CONFIDENTIAL_BALANCE_SHEET.png",
                "media_type": "image/png",
            },
        },
    }
    if meta_overrides:
        meta.update(meta_overrides)
    store.save_meta(meta)

    if results:
        store.flush_results(
            {r.question_id: r for r in results},
            ordered_ids=[r.question_id for r in results],
        )

    if ledger_entries is not None:
        lines = [json.dumps(entry, ensure_ascii=False) for entry in ledger_entries]
        if trailing_garbage_ledger:
            lines.append('{"truncated": true, "incomplete')
        store.ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return store


def test_build_health_report_computes_formats_warnings_fallback_and_role_costs(
    tmp_path: Path,
) -> None:
    results = [
        QuestionResult(
            question_id="q01",
            document_key="doc_alpha1111111111",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.STRING,
            status="ok",
            answer="【重要】公告",
            solver_path=SolverPath.EXTRACT,
        ),
        QuestionResult(
            question_id="q02",
            document_key="doc_alpha1111111111",
            question_type=QuestionType.THINKING,
            answer_format=AnswerFormat.NUMBER,
            status="ok",
            answer="1234.5",
            solver_path=SolverPath.THINKING_PYTHON,
        ),
        QuestionResult(
            question_id="q03",
            document_key="doc_alpha1111111111",
            question_type=QuestionType.THINKING,
            answer_format=AnswerFormat.NUMBER,
            status="ok",
            answer="999",
            solver_path=SolverPath.FALLBACK_NO_PYTHON,
            fallback_no_python=True,
        ),
        QuestionResult(
            question_id="q04",
            document_key="doc_beta22222222222",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.JSON,
            status="ok",
            answer='{"城市":"北京"}',
            json_repaired=True,
            solver_path=SolverPath.EXTRACT,
        ),
        QuestionResult(
            question_id="q05",
            document_key="doc_beta22222222222",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.JSON_ARRAY,
            status="failed",
            raw_answer="[{broken",
            error="Invalid JSON syntax",
            validation_errors=("Invalid JSON syntax",),
            solver_path=SolverPath.EXTRACT,
        ),
        # Defense-in-depth: even if status == "ok", malformed JSON must count as invalid/failed!
        QuestionResult(
            question_id="q06",
            document_key="doc_beta22222222222",
            question_type=QuestionType.STRUCTURE,
            answer_format=AnswerFormat.JSON_ARRAY,
            status="ok",
            answer="not valid json array",
            solver_path=SolverPath.STRUCTURE_DETERMINISTIC,
            vision_verified=True,
        ),
    ]
    warning = NormalizationWarning(
        question_id="q01",
        raw_question_type="这是误填的问题文本",
        normalized_question_type=QuestionType.EXTRACT,
        reason="defaulted to extract",
    )
    ledger_entries = [
        {
            "model_role": ModelRole.VISION_EXTRACT.value,
            "model_id": "qwen-vl-max",
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "estimated_cost_cny": 0.0048,
            "status": "ok",
        },
        {
            "model_role": ModelRole.TEXT_REASON.value,
            "model_id": "qwen-max",
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "total_tokens": 0,  # verify fallback to prompt + completion
            "estimated_cost_cny": 0.00216,
            "status": "ok",
        },
        {
            "model_role": ModelRole.TEXT_REASON.value,
            "model_id": "qwen-max",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_cny": 0.0,
            "status": "error",
        },
    ]

    store = _seed_run(
        tmp_path / "runs" / "r1",
        run_id="r1",
        results=results,
        meta_overrides={
            "question_count": 7,
            "pending_question_ids": ["q07"],
            "status": RunStatus.BUDGET_EXCEEDED.value,
            "budget_exceeded_reason": "max_calls",
            "normalization_warnings": [warning.model_dump(mode="json")],
        },
        ledger_entries=ledger_entries,
        trailing_garbage_ledger=True,
    )

    report = build_health_report(store)

    assert report.run_id == "r1"
    assert report.status == RunStatus.BUDGET_EXCEEDED.value
    assert report.budget_exceeded_reason == "max_calls"
    assert report.total_questions == 7
    assert report.evaluated_count == 6
    assert report.completed_count == 4
    assert report.failed_count == 2
    assert report.pending_count == 1
    assert report.pending_question_ids == ["q07"]
    assert report.completion_rate == round(4 / 7, 6)
    assert [f.question_id for f in report.failed_questions] == ["q05", "q06"]

    # Format validity across all 4 AnswerFormats
    assert report.format_validity["string"].total == 1
    assert report.format_validity["string"].valid == 1
    assert report.format_validity["string"].pass_rate == 1.0
    assert report.format_validity["number"].total == 2
    assert report.format_validity["number"].valid == 2
    assert report.format_validity["number"].pass_rate == 1.0
    assert report.format_validity["json"].total == 1
    assert report.format_validity["json"].valid == 1
    assert report.format_validity["json_array"].total == 2
    assert report.format_validity["json_array"].valid == 0
    assert report.format_validity["json_array"].pass_rate == 0.0
    assert report.strict_json_validity.total == 3
    assert report.strict_json_validity.valid == 1
    assert report.strict_json_validity.invalid == 2
    assert report.strict_json_validity.pass_rate == round(1 / 3, 6)
    assert report.json_repaired_count == 1

    # Question type breakdown & dirty-row normalization warning
    assert report.by_question_type["extract"].total == 3
    assert report.by_question_type["extract"].completed == 2
    assert report.by_question_type["extract"].failed == 1
    assert report.by_question_type["thinking"].total == 2
    assert report.by_question_type["thinking"].completed == 2
    assert report.by_question_type["structure"].total == 1
    assert report.by_question_type["structure"].failed == 1
    assert report.normalization_warning_count == 1
    assert report.normalization_warnings[0].question_id == "q01"

    # Fallback no python & solver paths
    assert report.thinking_question_count == 2
    assert report.fallback_no_python_count == 1
    assert report.fallback_no_python_rate == 0.5
    assert report.fallback_no_python_overall_rate == round(1 / 6, 6)
    assert report.fallback_no_python_ids == ["q03"]
    assert report.vision_verified_count == 1

    # Extensible Phase 2 / Phase 3 slots default disabled
    assert report.local_rerecognition.enabled is False
    assert report.local_rerecognition.trigger_rate is None
    assert report.subtotal_check.enabled is False
    assert report.subtotal_check.pass_rate is None

    # Ledger token usage grouped by Model Role
    assert report.token_usage.total_calls == 3
    assert report.token_usage.ok_calls == 2
    assert report.token_usage.error_calls == 1
    assert report.token_usage.total_tokens == 1800
    assert report.token_usage.estimated_cost_cny == round(0.0048 + 0.00216, 8)
    assert set(report.token_usage.by_model_role) == {
        "ocr",
        "vision_extract",
        "vision_verify",
        "vision_triage",
        "text_reason",
    }
    assert report.token_usage.by_model_role["text_reason"].calls == 2
    assert report.token_usage.by_model_role["text_reason"].error_calls == 1
    assert report.token_usage.by_model_role["text_reason"].total_tokens == 600

    # Write JSON & Markdown and ensure zero raw filenames leak
    paths = write_health_reports(store)
    assert paths.json_path.is_file()
    assert paths.md_path.is_file()
    json_text = paths.json_path.read_text(encoding="utf-8")
    md_text = paths.md_path.read_text(encoding="utf-8")
    for forbidden in ("SECRET_FINANCIAL_REPORT_2024.pdf", "CONFIDENTIAL_BALANCE_SHEET.png"):
        assert forbidden not in json_text
        assert forbidden not in md_text
    assert "doc_beta22222222222" in md_text
    assert "vision_extract" in md_text
    assert "q05" in md_text
    assert "q06" in md_text


def test_build_health_report_populates_phase2_and_phase3_slots_when_present(
    tmp_path: Path,
) -> None:
    store = _seed_run(
        tmp_path / "runs" / "r_phase3",
        run_id="r_phase3",
        results=[
            QuestionResult(
                question_id="q01",
                document_key="doc_alpha1111111111",
                question_type=QuestionType.THINKING,
                answer_format=AnswerFormat.NUMBER,
                status="ok",
                answer="100",
                solver_path=SolverPath.THINKING_PYTHON,
            )
        ],
        meta_overrides={
            "local_rerecognition": {
                "enabled": True,
                "evaluated_count": 10,
                "triggered_count": 3,
            },
            "subtotal_check": {
                "enabled": True,
                "checked_count": 8,
                "passed_count": 7,
                "failed_count": 1,
            },
        },
    )

    report = build_health_report(store)
    assert report.local_rerecognition.enabled is True
    assert report.local_rerecognition.evaluated_count == 10
    assert report.local_rerecognition.triggered_count == 3
    assert report.local_rerecognition.trigger_rate == 0.3

    assert report.subtotal_check.enabled is True
    assert report.subtotal_check.checked_count == 8
    assert report.subtotal_check.passed_count == 7
    assert report.subtotal_check.failed_count == 1
    assert report.subtotal_check.pass_rate == 0.875

    md = render_health_report_markdown(report)
    assert "0.3" in md or "30.00%" in md
    assert "87.50%" in md


def test_build_health_report_missing_run_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_health_report(RunStore(tmp_path / "runs" / "missing"))


def test_compare_runs_computes_metric_deltas_classifications_and_groupings_without_leaks(
    tmp_path: Path,
) -> None:
    results_a = [
        # unchanged
        QuestionResult(
            question_id="q01",
            document_key="doc_alpha1111111111",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.STRING,
            status="ok",
            answer="00123",
        ),
        # answer_changed
        QuestionResult(
            question_id="q02",
            document_key="doc_alpha1111111111",
            question_type=QuestionType.THINKING,
            answer_format=AnswerFormat.NUMBER,
            status="ok",
            answer="100",
            solver_path=SolverPath.FALLBACK_NO_PYTHON,
            fallback_no_python=True,
        ),
        # fixed (failed in A -> ok in B)
        QuestionResult(
            question_id="q03",
            document_key="doc_beta22222222222",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.JSON,
            status="failed",
            error="Invalid JSON syntax",
            validation_errors=("Invalid JSON syntax",),
        ),
        # regressed (ok in A -> failed in B)
        QuestionResult(
            question_id="q04",
            document_key="doc_beta22222222222",
            question_type=QuestionType.STRUCTURE,
            answer_format=AnswerFormat.NUMBER,
            status="ok",
            answer="5",
        ),
        # still_failed
        QuestionResult(
            question_id="q05",
            document_key="doc_beta22222222222",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.JSON_ARRAY,
            status="failed",
            error="Empty",
        ),
        # removed_in_b
        QuestionResult(
            question_id="q06",
            document_key="doc_alpha1111111111",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.STRING,
            status="ok",
            answer="old_only",
        ),
    ]
    results_b = [
        QuestionResult(
            question_id="q01",
            document_key="doc_alpha1111111111",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.STRING,
            status="ok",
            answer="00123",
        ),
        QuestionResult(
            question_id="q02",
            document_key="doc_alpha1111111111",
            question_type=QuestionType.THINKING,
            answer_format=AnswerFormat.NUMBER,
            status="ok",
            answer="120",
            solver_path=SolverPath.THINKING_PYTHON,
        ),
        QuestionResult(
            question_id="q03",
            document_key="doc_beta22222222222",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.JSON,
            status="ok",
            answer='{"k":1}',
        ),
        QuestionResult(
            question_id="q04",
            document_key="doc_beta22222222222",
            question_type=QuestionType.STRUCTURE,
            answer_format=AnswerFormat.NUMBER,
            status="failed",
            error="Vision verify failed",
        ),
        QuestionResult(
            question_id="q05",
            document_key="doc_beta22222222222",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.JSON_ARRAY,
            status="failed",
            error="Still broken",
        ),
        # added_in_b
        QuestionResult(
            question_id="q07",
            document_key="doc_beta22222222222",
            question_type=QuestionType.THINKING,
            answer_format=AnswerFormat.NUMBER,
            status="ok",
            answer="42",
            solver_path=SolverPath.THINKING_PYTHON,
        ),
    ]

    store_a = _seed_run(
        tmp_path / "runs" / "run_a",
        run_id="run_a",
        results=results_a,
        ledger_entries=[
            {
                "model_role": ModelRole.TEXT_REASON.value,
                "model_id": "qwen-max",
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "estimated_cost_cny": 0.001,
                "status": "ok",
            }
        ],
    )
    store_b = _seed_run(
        tmp_path / "runs" / "run_b",
        run_id="run_b",
        results=results_b,
        ledger_entries=[
            {
                "model_role": ModelRole.TEXT_REASON.value,
                "model_id": "qwen-max",
                "prompt_tokens": 200,
                "completion_tokens": 100,
                "total_tokens": 300,
                "estimated_cost_cny": 0.0025,
                "status": "ok",
            }
        ],
    )

    cmp = compare_runs(store_a, store_b)

    assert cmp.run_a_id == "run_a"
    assert cmp.run_b_id == "run_b"
    assert cmp.completed_count.run_a == 4
    assert cmp.completed_count.run_b == 4
    assert cmp.completed_count.delta == 0
    assert cmp.fallback_no_python_count.delta == -1
    assert cmp.fallback_no_python_rate.run_a == 1.0
    assert cmp.fallback_no_python_rate.run_b == 0.0
    assert cmp.fallback_no_python_rate.delta == -1.0
    assert cmp.strict_json_pass_rate.run_a == 0.0
    assert cmp.strict_json_pass_rate.run_b == 0.5
    assert cmp.strict_json_pass_rate.delta == 0.5
    assert cmp.total_tokens.delta == 150
    assert cmp.estimated_cost_cny.delta == 0.0015
    assert cmp.by_model_role["text_reason"].calls.delta == 0
    assert cmp.by_model_role["text_reason"].total_tokens.delta == 150

    assert cmp.summary.total == 7
    assert cmp.summary.unchanged == 1
    assert cmp.summary.still_failed == 1
    assert cmp.summary.answer_changed == 1
    assert cmp.summary.fixed == 1
    assert cmp.summary.regressed == 1
    assert cmp.summary.removed_in_b == 1
    assert cmp.summary.added_in_b == 1
    assert cmp.summary.changed == 5

    # Unchanged (q01) and still_failed (q05) are omitted from diffs
    assert [(d.question_id, d.change_kind) for d in cmp.diffs] == [
        ("q02", AnswerChangeKind.ANSWER_CHANGED),
        ("q03", AnswerChangeKind.FIXED),
        ("q04", AnswerChangeKind.REGRESSED),
        ("q06", AnswerChangeKind.REMOVED_IN_B),
        ("q07", AnswerChangeKind.ADDED_IN_B),
    ]

    # Grouped summaries
    assert cmp.by_question_type["extract"].total == 4
    assert cmp.by_question_type["extract"].fixed == 1
    assert cmp.by_question_type["extract"].removed_in_b == 1
    assert cmp.by_question_type["thinking"].total == 2
    assert cmp.by_question_type["thinking"].answer_changed == 1
    assert cmp.by_question_type["thinking"].added_in_b == 1
    assert cmp.by_question_type["structure"].regressed == 1

    assert cmp.by_answer_format["number"].total == 3
    assert cmp.by_answer_format["json"].fixed == 1
    assert cmp.by_document_key["doc_alpha1111111111"].total == 3
    assert cmp.by_document_key["doc_beta22222222222"].total == 4

    md = render_comparison_markdown(cmp)
    json_text = cmp.model_dump_json(indent=2)
    for forbidden in ("SECRET_FINANCIAL_REPORT_2024.pdf", "CONFIDENTIAL_BALANCE_SHEET.png"):
        assert forbidden not in md
        assert forbidden not in json_text
    assert "doc_alpha1111111111" in md
    assert "doc_beta22222222222" in md
    assert "answer_changed" in md
    assert "fixed" in md
    assert "regressed" in md


def test_resolve_run_store_accepts_run_id_or_directory_path(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    direct_dir = tmp_path / "custom_run_dir"
    _seed_run(work_dir / "runs" / "by_id", run_id="by_id", results=[])
    _seed_run(direct_dir, run_id="by_path", results=[])

    assert resolve_run_store(work_dir, "by_id").run_dir == work_dir / "runs" / "by_id"
    assert resolve_run_store(work_dir, str(direct_dir)).run_dir == direct_dir


def test_local_rerecognition_correction_rate_fallback_and_compare_delta(tmp_path: Path) -> None:
    store_meta = _seed_run(
        tmp_path / "runs" / "r_lr_meta",
        run_id="r_lr_meta",
        results=[
            QuestionResult(
                question_id="q01",
                document_key="doc_alpha1111111111",
                question_type=QuestionType.EXTRACT,
                answer_format=AnswerFormat.NUMBER,
                status="ok",
                answer="100",
            )
        ],
        meta_overrides={
            "local_rerecognition": {
                "enabled": True,
                "evaluated_count": 10,
                "triggered_count": 4,
                "total_attempts": 5,
                "corrected_count": 3,
                "skipped_count": 1,
            }
        },
    )
    report_meta = build_health_report(store_meta)
    assert report_meta.local_rerecognition.enabled is True
    assert report_meta.local_rerecognition.trigger_rate == 0.4
    assert report_meta.local_rerecognition.corrected_count == 3
    assert report_meta.local_rerecognition.correction_rate == 0.75
    assert report_meta.local_rerecognition.skipped_count == 1
    assert report_meta.local_rerecognition.total_attempts == 5

    md_meta = render_health_report_markdown(report_meta)
    assert "40.00%" in md_meta
    assert "75.00%" in md_meta

    store_fallback = _seed_run(
        tmp_path / "runs" / "r_lr_fb",
        run_id="r_lr_fb",
        results=[
            QuestionResult(
                question_id="q01",
                document_key="doc_alpha1111111111",
                question_type=QuestionType.EXTRACT,
                answer_format=AnswerFormat.NUMBER,
                status="ok",
                answer="100",
                local_rerecognition_attempts=1,
                local_rerecognition_triggers=("uncertain_cell",),
                local_rerecognition_corrected=True,
            ),
            QuestionResult(
                question_id="q02",
                document_key="doc_alpha1111111111",
                question_type=QuestionType.EXTRACT,
                answer_format=AnswerFormat.NUMBER,
                status="ok",
                answer="200",
                local_rerecognition_attempts=2,
                local_rerecognition_triggers=("validation_failed",),
                local_rerecognition_corrected=False,
            ),
            QuestionResult(
                question_id="q03",
                document_key="doc_alpha1111111111",
                question_type=QuestionType.EXTRACT,
                answer_format=AnswerFormat.STRING,
                status="ok",
                answer="ok",
            ),
            QuestionResult(
                question_id="q04",
                document_key="doc_alpha1111111111",
                question_type=QuestionType.EXTRACT,
                answer_format=AnswerFormat.STRING,
                status="ok",
                answer="skip",
                local_rerecognition_skip_reason="no_usable_bbox",
            ),
        ],
        meta_overrides={"stage2_options": {"enable_local_rerecognition": True}},
    )
    report_fb = build_health_report(store_fallback)
    assert report_fb.local_rerecognition.enabled is True
    assert report_fb.local_rerecognition.evaluated_count == 4
    assert report_fb.local_rerecognition.triggered_count == 2
    assert report_fb.local_rerecognition.total_attempts == 3
    assert report_fb.local_rerecognition.corrected_count == 1
    assert report_fb.local_rerecognition.skipped_count == 1
    assert report_fb.local_rerecognition.trigger_rate == 0.5
    assert report_fb.local_rerecognition.correction_rate == 0.5

    cmp = compare_runs(store_fallback, store_meta)
    assert cmp.local_rerecognition_correction_rate.run_a == 0.5
    assert cmp.local_rerecognition_correction_rate.run_b == 0.75
    assert cmp.local_rerecognition_correction_rate.delta == 0.25
    cmp_md = render_comparison_markdown(cmp)
    assert "75.00%" in cmp_md


def test_shared_table_with_an_unresolved_question_view_is_not_a_final_pass(tmp_path: Path) -> None:
    results = [
        QuestionResult(
            question_id=qid,
            document_key="doc",
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.NUMBER,
            answer=answer,
            status="ok",
            subtotal_checks=(
                TableSubtotalOutcome(
                    page_index=0,
                    table_id="monthly",
                    initial_passed=False,
                    final_passed=passed,
                ),
            ),
        )
        for qid, answer, passed in [("q1", "10", True), ("q2", "19", False)]
    ]
    report = build_health_report(_seed_run(tmp_path / "run", run_id="run", results=results))
    assert report.subtotal_check.checked_count == 1
    assert report.subtotal_check.initial_pass_rate == 0
    assert report.subtotal_check.repaired_count == 0
    assert report.subtotal_check.pass_rate == 0
