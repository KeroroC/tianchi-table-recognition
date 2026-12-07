"""Tests for Run resilience: retries, concurrency, budget circuit breaker, and --resume."""

from __future__ import annotations

import json
import multiprocessing
import os
import threading
import time
from pathlib import Path

import pytest
from openpyxl import load_workbook

from tests.fakes import FakeModelTransport
from tests.fixtures_factory import (
    SyntheticQuestionRow,
    create_synthetic_image,
    write_questions_workbook,
    write_submission_template,
)
from tianchi_table_recognition.config import AppConfig, load_config
from tianchi_table_recognition.dataset import load_dataset
from tianchi_table_recognition.gateway import (
    TransientTransportError,
    TransportRequest,
    TransportResponse,
)
from tianchi_table_recognition.models import (
    AnswerFormat,
    ModelRole,
    QuestionResult,
    QuestionType,
    RunStage,
    RunStatus,
    SolverPath,
)
from tianchi_table_recognition.pipeline import run_pipeline
from tianchi_table_recognition.reporting import compare_runs
from tianchi_table_recognition.run_store import RunResumeError, RunStore
from tianchi_table_recognition.stage1 import (
    PageArtifactCache,
    Stage1CacheMissError,
    extract_document,
)


def _build_resilience_dataset(
    tmp_path: Path, *, num_questions: int = 4
) -> tuple[Path, AppConfig, list[str]]:
    dataset_dir = tmp_path / "ds_resilience"
    docs_dir = dataset_dir / "docs"
    forbidden = ["secret_doc_a.png", "secret_doc_b.png"]
    create_synthetic_image(docs_dir / forbidden[0], label="DOC-A")
    create_synthetic_image(docs_dir / forbidden[1], label="DOC-B")

    rows: list[SyntheticQuestionRow] = []
    ids: list[str] = []
    for idx in range(1, num_questions + 1):
        qid = f"{idx:03d}"
        ids.append(qid)
        rows.append(
            SyntheticQuestionRow(
                id=qid,
                file_name=forbidden[(idx - 1) % 2],
                question_type="extract",
                question=f"指标{qid}是多少？",
                table_hint="汇总表",
                answer_format="number",
            )
        )

    write_questions_workbook(dataset_dir / "tests.xlsx", rows)
    write_submission_template(dataset_dir / "submission_template.xlsx", ids)
    work_dir = tmp_path / "work"
    cfg = load_config(
        env={
            "TTR_DATASET_DIR": str(dataset_dir),
            "TTR_DOCUMENTS_DIR": "docs",
            "TTR_WORK_DIR": str(work_dir),
            "TTR_RETRY_BASE_DELAY_SECONDS": "0.0",
            "TTR_RETRY_MAX_DELAY_SECONDS": "0.0",
        }
    )
    return dataset_dir, cfg, forbidden


def _stage1_json() -> str:
    return json.dumps(
        {
            "page_context_text": "汇总表",
            "tables": [
                {
                    "table_id": "t1",
                    "title": "汇总表",
                    "row_count": 2,
                    "col_count": 2,
                    "header_row_count": 1,
                    "cells": [
                        {"row": 0, "col": 0, "text": "项目", "uncertain": False},
                        {"row": 0, "col": 1, "text": "数值", "uncertain": False},
                        {"row": 1, "col": 0, "text": "指标", "uncertain": False},
                        {"row": 1, "col": 1, "text": "100", "uncertain": False},
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )


def test_pipeline_retries_transient_errors_and_isolates_exhausted_question_failure(
    tmp_path: Path,
) -> None:
    _, base_cfg, forbidden = _build_resilience_dataset(tmp_path, num_questions=3)
    cfg = base_cfg.model_copy(update={"max_concurrency": 2, "max_retries": 2})

    q_attempts: dict[str, int] = {}
    lock = threading.Lock()

    def _handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            return TransportResponse(
                content=_stage1_json(),
                prompt_tokens=80,
                completion_tokens=40,
                total_tokens=120,
            )
        qid = req.question_id or ""
        with lock:
            q_attempts[qid] = q_attempts.get(qid, 0) + 1
            attempt = q_attempts[qid]
        if qid == "001" and attempt <= 2:
            raise TransientTransportError("temporary 429", status_code=429)
        if qid == "002":
            raise TransientTransportError("persistent 503", status_code=503)
        return TransportResponse(
            content=str(int(qid) * 10),
            prompt_tokens=50,
            completion_tokens=10,
            total_tokens=60,
        )

    transport = FakeModelTransport(handler=_handler)
    summary = run_pipeline(
        cfg,
        transport,
        run_id="retry_iso",
        export=False,
    )

    assert summary.status == RunStatus.COMPLETED
    assert summary.total_questions == 3
    assert summary.succeeded_count == 2
    assert summary.failed_count == 1
    assert q_attempts["001"] == 3
    assert q_attempts["002"] == 3
    assert q_attempts["003"] == 1
    results = RunStore(summary.run_dir).load_results()
    assert results["001"].status == "ok" and results["001"].answer == "10"
    assert results["002"].status == "failed" and "503" in (results["002"].error or "")
    assert results["003"].status == "ok" and results["003"].answer == "30"
    transport.assert_no_filename_leak(forbidden)


def test_pipeline_runs_stage2_concurrently_within_max_concurrency(tmp_path: Path) -> None:
    _, base_cfg, _ = _build_resilience_dataset(tmp_path, num_questions=6)
    cfg = base_cfg.model_copy(update={"max_concurrency": 3})

    in_flight = 0
    peak_stage2 = 0
    seq = 0
    lock = threading.Lock()
    barrier = threading.Barrier(3, timeout=2.0)

    def _handler(req: TransportRequest) -> TransportResponse:
        nonlocal in_flight, peak_stage2, seq
        if req.model_role == ModelRole.VISION_EXTRACT:
            return TransportResponse(content=_stage1_json(), prompt_tokens=50, completion_tokens=20)
        with lock:
            in_flight += 1
            peak_stage2 = max(peak_stage2, in_flight)
            my_seq = seq
            seq += 1
        try:
            if my_seq < 3:
                barrier.wait()
            time.sleep(0.02)
            return TransportResponse(
                content=str(int(req.question_id or "0") * 100),
                prompt_tokens=40,
                completion_tokens=10,
            )
        finally:
            with lock:
                in_flight -= 1

    transport = FakeModelTransport(handler=_handler)
    summary = run_pipeline(cfg, transport, run_id="conc_stage2")

    assert summary.status == RunStatus.COMPLETED
    assert summary.succeeded_count == 6
    assert peak_stage2 == 3


def test_pipeline_budget_halt_saves_checkpoints_and_resume_skips_completed_questions(
    tmp_path: Path,
) -> None:
    _, base_cfg, forbidden = _build_resilience_dataset(tmp_path, num_questions=4)
    # 2 docs (2 vision calls) + 2 questions = 4 calls before tripping max_calls=4
    cfg_part1 = base_cfg.model_copy(update={"max_concurrency": 1, "max_calls": 4})

    transport = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "11", "002": "22", "003": "33", "004": "44"},
    )
    summary1 = run_pipeline(cfg_part1, transport, run_id="budget_resume_run", export=True)

    assert summary1.status == RunStatus.BUDGET_EXCEEDED
    assert summary1.budget_exceeded_reason == "max_calls"
    assert summary1.calls_used == 4
    assert summary1.succeeded_count == 2
    assert summary1.pending_count == 2
    assert summary1.submission_result is None
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 2
    assert transport.count_calls(ModelRole.TEXT_REASON) == 2

    # Resume with higher budget: must skip 001 & 002 (zero duplicate TEXT_REASON calls)
    # and hit Stage 1 disk cache (zero duplicate VISION_EXTRACT calls).
    cfg_part2 = base_cfg.model_copy(update={"max_concurrency": 1, "max_calls": None})
    summary2 = run_pipeline(
        cfg_part2,
        transport,
        run_id="budget_resume_run",
        resume=True,
        export=True,
    )

    assert summary2.status == RunStatus.COMPLETED
    assert summary2.skipped_count == 2
    assert summary2.succeeded_count == 4
    assert summary2.failed_count == 0
    assert summary2.pending_count == 0
    assert summary2.calls_used == 6
    assert summary2.submission_result is not None
    assert summary2.submission_result.exported_count == 4
    assert transport.count_calls(ModelRole.VISION_EXTRACT) == 2
    assert transport.count_calls(ModelRole.TEXT_REASON) == 4
    text_qids = [r.question_id for r in transport.requests if r.model_role == ModelRole.TEXT_REASON]
    assert text_qids == ["001", "002", "003", "004"]
    transport.assert_no_filename_leak(forbidden)


def test_pipeline_resume_enforces_cumulative_run_budget(tmp_path: Path) -> None:
    _, base_cfg, _ = _build_resilience_dataset(tmp_path, num_questions=4)
    cfg_part1 = base_cfg.model_copy(update={"max_concurrency": 1, "max_calls": 4})
    transport = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "11", "002": "22", "003": "33", "004": "44"},
    )
    summary1 = run_pipeline(cfg_part1, transport, run_id="cum_budget", export=False)
    assert summary1.status == RunStatus.BUDGET_EXCEEDED
    assert summary1.calls_used == 4

    # Resuming with same max_calls=4 must NOT allow 4 more calls.
    summary_same_cap = run_pipeline(
        cfg_part1, transport, run_id="cum_budget", resume=True, export=False
    )
    assert summary_same_cap.status == RunStatus.BUDGET_EXCEEDED
    assert summary_same_cap.calls_used == 4
    assert transport.count_calls() == 4

    # Raising max_calls=6 allows the remaining 2 calls and completes with cumulative calls_used=6.
    cfg_part2 = base_cfg.model_copy(update={"max_concurrency": 1, "max_calls": 6})
    summary2 = run_pipeline(cfg_part2, transport, run_id="cum_budget", resume=True, export=True)
    assert summary2.status == RunStatus.COMPLETED
    assert summary2.calls_used == 6
    assert transport.count_calls() == 6


@pytest.mark.parametrize(
    ("column", "value", "recomputed"),
    [
        ("question", "新版指标是多少？", ["001"]),
        ("table_hint", None, ["001"]),
        ("answer_format", "string", ["001"]),
        ("question_type", "thinking", ["001"]),
        ("question_type", " EXTRACT ", []),
        ("document", "NEW", ["001", "003"]),
    ],
)
def test_resume_recomputes_only_questions_with_changed_inputs(
    tmp_path: Path, column: str, value: str | None, recomputed: list[str],
) -> None:
    _, cfg, docs = _build_resilience_dataset(tmp_path, num_questions=3)
    cfg = cfg.model_copy(update={"max_concurrency": 1})
    old = {"001": "11", "002": "22", "003": "33"}
    first = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()}, question_responses=old,
    )
    run_pipeline(cfg, first, run_id="base")

    if column == "document":
        create_synthetic_image(cfg.documents_dir_path / docs[0], label="NEW")
    else:
        wb = load_workbook(cfg.questions_path)
        ws = wb.active
        assert ws is not None
        headers = [cell.value for cell in ws[1]]
        ws.cell(2, headers.index(column) + 1).value = value
        wb.save(cfg.questions_path)
        wb.close()

    response = "RESULT = 99" if value == "thinking" else "99"
    resumed = FakeModelTransport(role_responses={
        ModelRole.VISION_EXTRACT: _stage1_json(), ModelRole.TEXT_REASON: response,
    })
    summary = run_pipeline(cfg, resumed, run_id="base", resume=True)
    assert summary.submission_result is not None
    wb = load_workbook(summary.submission_result.output_path, read_only=True)
    try:
        assert wb.active is not None
        assert list(wb.active.values)[1:] == [
            (qid, "99" if qid in recomputed else answer) for qid, answer in old.items()
        ]
    finally:
        wb.close()
    assert summary.skipped_count == len(old) - len(recomputed)
    assert [r.question_id for r in resumed.requests if r.model_role == ModelRole.TEXT_REASON] == (
        recomputed
    )
    assert resumed.count_calls(ModelRole.VISION_EXTRACT) == int(column == "document")


def test_pipeline_keyboard_interrupt_drains_inflight_and_resumes_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, base_cfg, _ = _build_resilience_dataset(tmp_path, num_questions=4)
    cfg = base_cfg.model_copy(update={"max_concurrency": 2})

    entered_lock = threading.Lock()
    first_completed = threading.Event()
    interrupt_gate = threading.Event()

    def _interrupt_handler(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            return TransportResponse(content=_stage1_json(), prompt_tokens=40, completion_tokens=20)
        if req.question_id == "001":
            first_completed.set()
            return TransportResponse(content="101", prompt_tokens=30, completion_tokens=10)
        if req.question_id == "002":
            first_completed.wait(timeout=2.0)
            interrupt_gate.wait(timeout=2.0)
            return TransportResponse(content="202", prompt_tokens=30, completion_tokens=10)
        return TransportResponse(content="999", prompt_tokens=30, completion_tokens=10)

    # Simulate KeyboardInterrupt in wait() once 001 completes while 002 is in-flight
    import concurrent.futures as cf

    orig_wait = cf.wait
    tripped = False

    def _interrupting_wait(fs: object, *args: object, **kwargs: object) -> object:
        nonlocal tripped
        with entered_lock:
            if not tripped and first_completed.is_set():
                tripped = True
                interrupt_gate.set()
                raise KeyboardInterrupt()
        return orig_wait(fs, *args, **kwargs)  # type: ignore[arg-type]

    transport = FakeModelTransport(handler=_interrupt_handler)
    monkeypatch.setattr("tianchi_table_recognition.pipeline.wait", _interrupting_wait)
    summary1 = run_pipeline(cfg, transport, run_id="kb_int_run", export=False)

    assert summary1.status == RunStatus.INTERRUPTED
    # Both 001 and in-flight 002 should be drained and checkpointed; 003/004 never started
    assert summary1.succeeded_count >= 1
    assert summary1.pending_count >= 1

    transport2 = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "999", "002": "999", "003": "303", "004": "404"},
    )
    summary2 = run_pipeline(cfg, transport2, run_id="kb_int_run", resume=True, export=True)
    assert summary2.status == RunStatus.COMPLETED
    assert summary2.skipped_count == summary1.succeeded_count
    assert summary2.succeeded_count == 4
    assert transport2.count_calls(ModelRole.TEXT_REASON) == 4 - summary1.succeeded_count


def test_pipeline_fresh_run_with_existing_run_id_clears_stale_results(tmp_path: Path) -> None:
    _, cfg, _ = _build_resilience_dataset(tmp_path, num_questions=2)
    t1 = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "11", "002": "22"},
    )
    s1 = run_pipeline(cfg, t1, run_id="reused_id", export=False)
    assert s1.succeeded_count == 2

    t2 = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "88", "002": "99"},
    )
    s2 = run_pipeline(
        cfg.model_copy(update={"max_concurrency": 1, "max_calls": 1}),
        t2,
        run_id="reused_id",
        resume=False,
        export=False,
    )
    assert s2.status == RunStatus.BUDGET_EXCEEDED
    assert s2.succeeded_count == 1
    results = RunStore(s2.run_dir).load_results()
    assert results["001"].answer == "88"
    assert "002" not in results


def test_pipeline_budget_halt_on_max_cost_cny(tmp_path: Path) -> None:
    _, base_cfg, _ = _build_resilience_dataset(tmp_path, num_questions=3)
    # Default FakeModelTransport: 100 input + 40 output tokens.
    # qwen-vl-max: 0.1*0.003 + 0.04*0.009 = 0.00066/call -> 2 vision calls = 0.00132 CNY
    # qwen-max: 0.1*0.0024 + 0.04*0.0096 = 0.000624/call -> 1 text call = 0.001944 CNY
    # Setting max_cost_cny=0.0018 allows 2 vision + 1 text call, then halts before q002.
    cfg = base_cfg.model_copy(update={"max_concurrency": 1, "max_cost_cny": 0.0018})
    transport = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "10", "002": "20", "003": "30"},
    )

    summary = run_pipeline(cfg, transport, run_id="cost_cap_run", export=True)

    assert summary.status == RunStatus.BUDGET_EXCEEDED
    assert summary.budget_exceeded_reason == "max_cost_cny"
    assert summary.succeeded_count == 1
    assert summary.pending_count == 2
    assert summary.calls_used == 3
    assert summary.cost_cny_used > 0.0018
    assert summary.submission_result is None


def test_pipeline_resumes_from_hard_crash_checkpoints_with_truncated_line(tmp_path: Path) -> None:
    _, base_cfg, _ = _build_resilience_dataset(tmp_path, num_questions=3)
    cfg = base_cfg.model_copy(update={"max_concurrency": 1})
    run_id = "crash_recovery_run"
    run_dir = cfg.work_dir / "runs" / run_id
    store = RunStore(run_dir)
    loaded = load_dataset(cfg.questions_path, cfg.documents_dir_path)
    store.save_meta({"run_id": run_id, "status": "running", "selected_ids": None})
    store.record_result(
        QuestionResult(
            question_id="001",
            document_key=loaded.questions[0].document_key,
            input_fingerprint=loaded.input_fingerprints["001"],
            question_type=QuestionType.EXTRACT,
            answer_format=AnswerFormat.NUMBER,
            status="ok",
            answer="101",
            raw_answer="101",
            solver_path=SolverPath.EXTRACT,
        )
    )
    # Simulate sudden SIGKILL mid-write on checkpoints.jsonl without results.json
    with store.checkpoints_path.open("ab") as fh:
        fh.write('{"question_id":"002","answer":"测'.encode()[:-1])
    store.ledger_path.write_bytes('{"error":"测'.encode()[:-1])

    transport = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "999", "002": "202", "003": "303"},
    )
    summary = run_pipeline(cfg, transport, run_id=run_id, resume=True, export=True)

    assert summary.status == RunStatus.COMPLETED
    assert summary.skipped_count == 1
    assert summary.succeeded_count == 3
    assert len(store.load_ledger_entries()) == transport.count_calls()
    # Recover the appended rows from the journal alone after the truncated record.
    store.results_path.unlink()
    results = store.load_results()
    assert results["001"].answer == "101"
    assert results["002"].answer == "202"
    assert results["003"].answer == "303"
    called_qids = [
        r.question_id for r in transport.requests if r.model_role == ModelRole.TEXT_REASON
    ]
    assert called_qids == ["002", "003"]


def test_resume_counts_interrupted_request_against_call_limit(tmp_path: Path) -> None:
    _, cfg, _ = _build_resilience_dataset(tmp_path, num_questions=1)
    cfg = cfg.model_copy(update={"max_concurrency": 1, "max_calls": 2})

    def interrupt_during_answer(request: TransportRequest) -> TransportResponse:
        if request.question_id:
            raise KeyboardInterrupt
        return TransportResponse(content=_stage1_json(), prompt_tokens=10, completion_tokens=5)

    transport = FakeModelTransport(handler=interrupt_during_answer)
    interrupted = run_pipeline(cfg, transport, run_id="interrupted")
    assert interrupted.status == RunStatus.INTERRUPTED
    assert interrupted.calls_used == transport.count_calls() == 2
    ledger = RunStore(interrupted.run_dir).load_ledger_entries()
    assert [(entry["status"], entry["question_id"]) for entry in ledger] == [
        ("ok", None), ("error", "001"),
    ]

    resumed = FakeModelTransport(question_responses={"001": "42"})
    halted = run_pipeline(cfg, resumed, run_id="interrupted", resume=True)
    assert resumed.count_calls() == 0
    assert halted.status == RunStatus.BUDGET_EXCEEDED
    assert halted.calls_used == 2

    raised_cap = cfg.model_copy(update={"max_calls": 3})
    finished = run_pipeline(raised_cap, resumed, run_id="interrupted", resume=True)
    assert resumed.count_calls() == 1
    assert finished.status == RunStatus.COMPLETED
    assert finished.calls_used == 3


def _exit_during_answer(cfg: AppConfig) -> None:
    def terminate(request: TransportRequest) -> TransportResponse:
        if request.question_id:
            os._exit(42)
        return TransportResponse(content=_stage1_json())

    run_pipeline(cfg, FakeModelTransport(handler=terminate), run_id="hard-exit")


def test_dispatched_call_survives_process_exit(tmp_path: Path) -> None:
    _, cfg, _ = _build_resilience_dataset(tmp_path, num_questions=1)
    cfg = cfg.model_copy(update={"max_concurrency": 1, "max_calls": 2})
    child = multiprocessing.get_context("spawn").Process(target=_exit_during_answer, args=(cfg,))
    child.start()
    child.join(10)
    try:
        assert child.exitcode == 42
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    resumed = FakeModelTransport(question_responses={"001": "21"})
    halted = run_pipeline(cfg, resumed, run_id="hard-exit", resume=True)
    assert resumed.count_calls() == 0
    assert halted.status == RunStatus.BUDGET_EXCEEDED
    assert halted.calls_used == 2


def test_legacy_partial_ledger_with_entries_after_snapshot(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    meta = {"calls_used": 4, "cost_cny_used": 4.0, "updated_at": "2026-01-01T12:00:00+00:00"}
    store.save_meta(meta)
    with store.ledger_path.open("w") as fh:
        for hour in (8, 9, 10, 13):
            entry = {"timestamp": f"2026-01-01T{hour:02}:00:00+00:00", "estimated_cost_cny": 1.0}
            fh.write(json.dumps(entry) + "\n")
    assert store.load_prior_usage(meta) == (5, 5.0)


@pytest.mark.parametrize("ledger_state", ["intact", "missing", "partial"])
def test_resume_legacy_result_recomputes_once_and_keeps_usage(
    tmp_path: Path, ledger_state: str,
) -> None:
    _, cfg, _ = _build_resilience_dataset(tmp_path, num_questions=2)
    first = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "11", "002": "22"},
    )
    initial = run_pipeline(cfg, first, run_id="legacy")
    store = RunStore(initial.run_dir)
    reference = RunStore(initial.run_dir.with_name("reference"))
    reference.save_meta({
        "run_id": "reference",
        "calls_used": initial.calls_used,
        "cost_cny_used": initial.cost_cny_used,
    })
    # Legacy consolidated results predate fingerprints. Keep 002 as a modern checkpoint.
    snapshot = json.loads(store.results_path.read_text())
    snapshot["001"].pop("input_fingerprint")
    store.results_path.write_text(json.dumps(snapshot))
    store.checkpoints_path.unlink()
    if ledger_state == "missing":
        store.ledger_path.unlink()
    elif ledger_state == "partial":
        entries = store.ledger_path.read_text().splitlines(keepends=True)
        store.ledger_path.write_text("".join(entries[1:]))

    resumed = FakeModelTransport(question_responses={"001": "99"})
    capped = cfg.model_copy(update={"max_calls": initial.calls_used})
    halted = run_pipeline(capped, resumed, run_id="legacy", resume=True)
    assert halted.status == RunStatus.BUDGET_EXCEEDED
    assert (halted.succeeded_count, halted.pending_count) == (1, 1)
    assert resumed.count_calls() == 0
    assert set(store.load_results()) == {"002"}
    assert set(json.loads(store.results_path.read_text())) == {"002"}
    assert (store.load_meta() or {})["invalidated_checkpoints"] == {
        "001": "missing input fingerprint"
    }

    recalc = run_pipeline(cfg, resumed, run_id="legacy", resume=True)
    assert recalc.calls_used == initial.calls_used + 1
    assert recalc.cost_cny_used > initial.cost_cny_used
    assert recalc.skipped_count == 1
    assert store.load_results()["001"].answer == "99"
    # A crash after appending the new call can leave the last metadata snapshot behind.
    meta = store.load_meta() or {}
    meta.update(calls_used=initial.calls_used, cost_cny_used=initial.cost_cny_used)
    store.save_meta(meta)
    repeat = run_pipeline(cfg, resumed, run_id="legacy", resume=True)
    assert repeat.skipped_count == 2
    assert (repeat.calls_used, repeat.cost_cny_used) == (recalc.calls_used, recalc.cost_cny_used)
    assert resumed.count_calls() == 1
    usage = json.loads(store.health_report_json_path.read_text())["token_usage"]
    assert usage["total_calls"] == repeat.calls_used
    assert usage["estimated_cost_cny"] == pytest.approx(repeat.cost_cny_used)
    entries = store.load_ledger_entries()
    assert usage["unlogged_calls"] == repeat.calls_used - len(entries)
    assert usage["total_tokens"] == sum(entry["total_tokens"] for entry in entries)
    if ledger_state != "intact":
        assert "Historical usage without ledger entries" in store.health_report_md_path.read_text()
    comparison = compare_runs(reference, store)
    assert comparison.total_calls.delta == 1
    assert comparison.estimated_cost_cny.delta == pytest.approx(entries[-1]["estimated_cost_cny"])


def test_resume_subset_drops_stale_answers_outside_selection(tmp_path: Path) -> None:
    _, cfg, docs = _build_resilience_dataset(tmp_path, num_questions=3)
    transport = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "11", "002": "22", "003": "33"},
    )
    initial = run_pipeline(cfg, transport, run_id="subset")
    create_synthetic_image(cfg.documents_dir_path / docs[1], label="NEW")
    resumed = run_pipeline(
        cfg, transport, run_id="subset", selected_ids=["001"], resume=True, allow_partial=True,
    )
    assert resumed.calls_used == initial.calls_used
    assert resumed.submission_result is not None
    assert resumed.submission_result.missing_ids == ["002"]
    assert set(RunStore(resumed.run_dir).load_results()) == {"001", "003"}
    report = json.loads(RunStore(resumed.run_dir).health_report_json_path.read_text())
    assert (report["completed_count"], report["total_questions"]) == (2, 3)
    assert report["pending_question_ids"] == ["002"]
    finished = run_pipeline(cfg, transport, run_id="subset", resume=True)
    assert finished.succeeded_count == 3


def test_pipeline_resume_retries_failed_questions_while_skipping_succeeded(
    tmp_path: Path,
) -> None:
    _, base_cfg, _ = _build_resilience_dataset(tmp_path, num_questions=2)
    cfg = base_cfg.model_copy(update={"max_concurrency": 1, "max_retries": 0})

    def _flaky_q2(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            return TransportResponse(content=_stage1_json(), prompt_tokens=50, completion_tokens=20)
        if req.question_id == "002":
            raise RuntimeError("boom on first run")
        return TransportResponse(content="111", prompt_tokens=30, completion_tokens=10)

    summary1 = run_pipeline(
        cfg,
        FakeModelTransport(handler=_flaky_q2),
        run_id="retry_failed_run",
        export=False,
    )
    assert summary1.succeeded_count == 1
    assert summary1.failed_count == 1

    transport2 = FakeModelTransport(
        role_responses={ModelRole.VISION_EXTRACT: _stage1_json()},
        question_responses={"001": "999", "002": "222"},
    )
    summary2 = run_pipeline(
        cfg,
        transport2,
        run_id="retry_failed_run",
        resume=True,
        export=True,
    )
    assert summary2.status == RunStatus.COMPLETED
    assert summary2.skipped_count == 1
    assert summary2.succeeded_count == 2
    assert [
        r.question_id for r in transport2.requests if r.model_role == ModelRole.TEXT_REASON
    ] == ["002"]
    results = RunStore(summary2.run_dir).load_results()
    assert results["001"].answer == "111"
    assert results["002"].answer == "222"


def test_pipeline_resume_requires_run_id_and_existing_run(tmp_path: Path) -> None:
    _, cfg, _ = _build_resilience_dataset(tmp_path, num_questions=1)
    transport = FakeModelTransport()

    with pytest.raises(RunResumeError, match=r"run[-_]id"):
        run_pipeline(cfg, transport, resume=True)

    with pytest.raises(FileNotFoundError):
        run_pipeline(cfg, transport, run_id="missing_run_id", resume=True)


def test_extract_document_cache_only_raises_without_calling_transport(tmp_path: Path) -> None:
    _, cfg, _ = _build_resilience_dataset(tmp_path, num_questions=1)
    loaded = load_dataset(cfg.questions_path, cfg.documents_dir_path)
    doc_ref = next(iter(loaded.documents.values()))
    transport = FakeModelTransport()

    from tianchi_table_recognition.gateway import ModelGateway

    gw = ModelGateway(
        config=cfg,
        transport=transport,
        run_id="cache_only_test",
        ledger_path=tmp_path / "work" / "runs" / "cache_only_test" / "audit.jsonl",
    )
    cache = PageArtifactCache(tmp_path / "work" / "cache")

    with pytest.raises(Stage1CacheMissError):
        extract_document(doc_ref=doc_ref, gateway=gw, cache=cache, cache_only=True)

    assert transport.count_calls() == 0


def test_pipeline_stage2_only_uses_cache_only_without_vision_calls(tmp_path: Path) -> None:
    _, cfg, _ = _build_resilience_dataset(tmp_path, num_questions=2)
    transport1 = FakeModelTransport(role_responses={ModelRole.VISION_EXTRACT: _stage1_json()})
    s1 = run_pipeline(cfg, transport1, run_id="s1_only", stage=RunStage.STAGE1, export=False)
    assert s1.status == RunStatus.STAGE1_COMPLETED
    assert transport1.count_calls(ModelRole.VISION_EXTRACT) == 2
    assert transport1.count_calls(ModelRole.TEXT_REASON) == 0

    transport2 = FakeModelTransport(question_responses={"001": "11", "002": "22"})
    s2 = run_pipeline(cfg, transport2, run_id="s2_only", stage=RunStage.STAGE2, export=True)
    assert s2.status == RunStatus.COMPLETED
    assert s2.succeeded_count == 2
    assert transport2.count_calls(ModelRole.VISION_EXTRACT) == 0
    assert transport2.count_calls(ModelRole.TEXT_REASON) == 2
