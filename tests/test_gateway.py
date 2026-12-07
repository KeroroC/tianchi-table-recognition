"""Tests for ModelGateway compliance allowlists, ModelTransport seam, and audit ledger."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.fakes import FakeModelTransport
from tianchi_table_recognition.config import CLIOverrides, load_config
from tianchi_table_recognition.gateway import (
    BudgetExceededError,
    ComplianceError,
    ModelGateway,
    TransientTransportError,
    TransportRequest,
    TransportResponse,
)
from tianchi_table_recognition.models import ModelRole


def test_unusable_ocr_completion_still_charges_the_reported_tokens(tmp_path: Path) -> None:
    config = load_config(env={"TTR_MAX_COST_CNY": "0.0007"})
    response = TransportResponse(
        content="",
        prompt_tokens=1000,
        completion_tokens=1000,
        total_tokens=2000,
        error="truncated OCR result",
    )
    gateway = ModelGateway(
        config,
        FakeModelTransport(handler=lambda _: response),
        "truncated",
        tmp_path / "ledger.jsonl",
    )
    with pytest.raises(ValueError, match="truncated"):
        gateway.invoke(model_role=ModelRole.OCR, system_prompt="", user_prompt="", stage="stage1")
    entry = json.loads(gateway.ledger_path.read_text())
    assert (entry["status"], entry["total_tokens"], entry["estimated_cost_cny"]) == (
        "error",
        2000,
        0.0008,
    )
    with pytest.raises(BudgetExceededError, match="max_cost_cny"):
        gateway.check_budget()


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://api.openai.com/v1",
        "http://dashscope.aliyuncs.com/compatible-mode/v1",
        "https://evil-dashscope.aliyuncs.com/compatible-mode/v1",
        "https://dashscope.aliyuncs.com.evil.com/v1",
        "http://localhost:11434/v1",
        "https://user:pass@dashscope.aliyuncs.com/compatible-mode/v1",
    ],
)
def test_gateway_rejects_non_bailian_endpoint_before_calling_transport(
    tmp_path: Path, bad_url: str
) -> None:
    cfg = load_config(env={"TTR_BAILIAN_BASE_URL": bad_url})
    transport = FakeModelTransport()

    with pytest.raises(ComplianceError, match="Bailian"):
        ModelGateway(
            config=cfg,
            transport=transport,
            run_id="run-bad-url",
            ledger_path=tmp_path / "run-bad-url" / "audit_ledger.jsonl",
        )

    assert transport.count_calls() == 0


@pytest.mark.parametrize(
    "bad_model",
    [
        "gpt-4o",
        "claude-3-5-sonnet",
        "llama-3.1-70b",
        "deepseek-r1",
        "local/qwen-max",
        "openai/qwen-max",
        "   ",
    ],
)
def test_gateway_rejects_non_qwen_model_immediately(tmp_path: Path, bad_model: str) -> None:
    cfg = load_config(env={"TTR_MODEL_TEXT_REASON": bad_model})
    transport = FakeModelTransport()

    with pytest.raises(ComplianceError, match="qwen"):
        ModelGateway(
            config=cfg,
            transport=transport,
            run_id="run-bad-model",
            ledger_path=tmp_path / "run-bad-model" / "audit_ledger.jsonl",
        )

    assert transport.count_calls() == 0


def test_gateway_rejects_empty_cli_model_immediately(tmp_path: Path) -> None:
    cfg = load_config(env={}, cli_overrides=CLIOverrides(text_reason_model=""))
    transport = FakeModelTransport()

    with pytest.raises(ComplianceError, match="qwen"):
        ModelGateway(
            config=cfg,
            transport=transport,
            run_id="run-empty-model",
            ledger_path=tmp_path / "run-empty-model" / "audit_ledger.jsonl",
        )

    assert transport.count_calls() == 0


def test_gateway_allows_compliant_qwen_models_and_writes_run_isolated_ledger(
    tmp_path: Path,
) -> None:
    cfg = load_config(
        env={
            "TTR_BAILIAN_BASE_URL": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            "TTR_MODEL_TEXT_REASON": "qwen2.5-72b-instruct",
        }
    )
    transport = FakeModelTransport(
        handler=lambda req: TransportResponse(
            content="42",
            prompt_tokens=500,
            completion_tokens=100,
            total_tokens=600,
        )
    )
    ledger_a = tmp_path / "runs" / "run_a" / "audit_ledger.jsonl"
    ledger_b = tmp_path / "runs" / "run_b" / "audit_ledger.jsonl"

    gw_a = ModelGateway(config=cfg, transport=transport, run_id="run_a", ledger_path=ledger_a)
    gw_b = ModelGateway(config=cfg, transport=transport, run_id="run_b", ledger_path=ledger_b)

    resp = gw_a.invoke(
        model_role=ModelRole.TEXT_REASON,
        system_prompt="sys",
        user_prompt="doc_abc question",
        stage="stage2_extract",
        document_key="doc_abc",
        question_id="001",
    )
    gw_b.invoke(
        model_role=ModelRole.VISION_EXTRACT,
        system_prompt="sys",
        user_prompt="doc_xyz",
        stage="stage1_page_extract",
        document_key="doc_xyz",
    )

    assert resp.content == "42"
    lines_a = [json.loads(line) for line in ledger_a.read_text(encoding="utf-8").splitlines()]
    lines_b = [json.loads(line) for line in ledger_b.read_text(encoding="utf-8").splitlines()]
    assert len(lines_a) == 1
    assert len(lines_b) == 1

    entry_a = lines_a[0]
    assert entry_a["run_id"] == "run_a"
    assert entry_a["model_role"] == "text_reason"
    assert entry_a["model_id"] == "qwen2.5-72b-instruct"
    assert entry_a["endpoint_host"] == "dashscope-intl.aliyuncs.com"
    assert entry_a["prompt_tokens"] == 500
    assert entry_a["completion_tokens"] == 100
    assert entry_a["total_tokens"] == 600
    assert entry_a["estimated_cost_cny"] > 0
    assert entry_a["status"] == "ok"


def test_fake_transport_detects_filename_leak_and_passes_when_clean() -> None:
    transport = FakeModelTransport()
    transport.send(
        TransportRequest(
            model_role=ModelRole.TEXT_REASON,
            model_id="qwen-max",
            system_prompt="sys",
            user_prompt="Answer using doc_a1b2c3d4",
            stage="stage2_extract",
            document_key="doc_a1b2c3d4",
            question_id="1",
        )
    )
    transport.assert_no_filename_leak(["secret_report.png"])

    transport.send(
        TransportRequest(
            model_role=ModelRole.TEXT_REASON,
            model_id="qwen-max",
            system_prompt="sys",
            user_prompt="Look at secret_report.png",
            stage="stage2_extract",
            document_key="doc_a1b2c3d4",
            question_id="2",
        )
    )
    with pytest.raises(AssertionError, match="secret_report.png"):
        transport.assert_no_filename_leak(["secret_report.png"])


def test_gateway_enforces_concurrency_cap_and_thread_safe_ledger(tmp_path: Path) -> None:
    cfg = load_config(env={"TTR_WORK_DIR": str(tmp_path / "work")})
    in_flight = 0
    peak_in_flight = 0
    call_seq = 0
    counter_lock = threading.Lock()
    first_wave_barrier = threading.Barrier(2, timeout=2.0)

    def _handler(req: TransportRequest) -> TransportResponse:
        nonlocal in_flight, peak_in_flight, call_seq
        with counter_lock:
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            my_seq = call_seq
            call_seq += 1
        try:
            if my_seq < 2:
                first_wave_barrier.wait()
            time.sleep(0.02)
            return TransportResponse(
                content=f"ans:{req.question_id}",
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            )
        finally:
            with counter_lock:
                in_flight -= 1

    transport = FakeModelTransport(handler=_handler)
    ledger = tmp_path / "runs" / "run_conc" / "audit_ledger.jsonl"
    gw = ModelGateway(
        config=cfg,
        transport=transport,
        run_id="run_conc",
        ledger_path=ledger,
        max_concurrency=2,
    )

    def _call(idx: int) -> str:
        resp = gw.invoke(
            model_role=ModelRole.TEXT_REASON,
            system_prompt="sys",
            user_prompt=f"doc_1 q{idx}",
            stage="stage2_extract",
            document_key="doc_1",
            question_id=f"q{idx}",
        )
        return resp.content

    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(_call, range(8)))

    assert outputs == [f"ans:q{i}" for i in range(8)]
    assert peak_in_flight == 2
    assert transport.count_calls() == 8
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 8
    assert all(entry["status"] == "ok" for entry in entries)


def test_gateway_retries_transient_errors_with_exponential_backoff(tmp_path: Path) -> None:
    cfg = load_config(env={"TTR_WORK_DIR": str(tmp_path / "work")})
    attempts = 0
    sleeps: list[float] = []

    def _handler(req: TransportRequest) -> TransportResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TransientTransportError("HTTP 429 rate limited", status_code=429)
        if attempts == 2:
            raise TimeoutError("transient read timeout")
        return TransportResponse(
            content="recovered",
            prompt_tokens=30,
            completion_tokens=10,
            total_tokens=40,
        )

    transport = FakeModelTransport(handler=_handler)
    ledger = tmp_path / "runs" / "run_retry" / "audit_ledger.jsonl"
    gw = ModelGateway(
        config=cfg,
        transport=transport,
        run_id="run_retry",
        ledger_path=ledger,
        max_retries=3,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=16.0,
        sleep_fn=sleeps.append,
    )

    resp = gw.invoke(
        model_role=ModelRole.TEXT_REASON,
        system_prompt="sys",
        user_prompt="doc_1 q1",
        stage="stage2_extract",
        document_key="doc_1",
        question_id="q1",
    )

    assert resp.content == "recovered"
    assert attempts == 3
    assert sleeps == [0.5, 1.0]
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert [(e["status"], e["attempt"]) for e in entries] == [
        ("error", 1),
        ("error", 2),
        ("ok", 3),
    ]


def test_gateway_exhausts_transient_retries_with_capped_delay(tmp_path: Path) -> None:
    cfg = load_config(env={"TTR_WORK_DIR": str(tmp_path / "work")})
    sleeps: list[float] = []

    def _handler(req: TransportRequest) -> TransportResponse:
        raise TransientTransportError("503 service unavailable", status_code=503)

    transport = FakeModelTransport(handler=_handler)
    ledger = tmp_path / "runs" / "run_exhaust" / "audit_ledger.jsonl"
    gw = ModelGateway(
        config=cfg,
        transport=transport,
        run_id="run_exhaust",
        ledger_path=ledger,
        max_retries=3,
        retry_base_delay_seconds=1.0,
        retry_max_delay_seconds=2.5,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(TransientTransportError, match="503"):
        gw.invoke(
            model_role=ModelRole.TEXT_REASON,
            system_prompt="sys",
            user_prompt="doc_1 q1",
            stage="stage2_extract",
            document_key="doc_1",
            question_id="q1",
        )

    assert transport.count_calls() == 4
    assert sleeps == [1.0, 2.0, 2.5]
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 4
    assert all(e["status"] == "error" for e in entries)


def test_gateway_does_not_retry_non_transient_errors(tmp_path: Path) -> None:
    cfg = load_config(env={"TTR_WORK_DIR": str(tmp_path / "work")})
    sleeps: list[float] = []

    class _ClientBadRequestError(RuntimeError):
        status_code = 400

    def _handler(req: TransportRequest) -> TransportResponse:
        raise _ClientBadRequestError("invalid request payload")

    transport = FakeModelTransport(handler=_handler)
    gw = ModelGateway(
        config=cfg,
        transport=transport,
        run_id="run_non_transient",
        ledger_path=tmp_path / "runs" / "run_non_transient" / "audit.jsonl",
        max_retries=3,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(_ClientBadRequestError):
        gw.invoke(
            model_role=ModelRole.TEXT_REASON,
            system_prompt="sys",
            user_prompt="doc_1 q1",
            stage="stage2_extract",
        )

    assert transport.count_calls() == 1
    assert sleeps == []


def test_gateway_budget_max_calls_trips_under_concurrency_without_extra_calls(
    tmp_path: Path,
) -> None:
    cfg = load_config(env={"TTR_WORK_DIR": str(tmp_path / "work")})

    def _slow_handler(req: TransportRequest) -> TransportResponse:
        time.sleep(0.01)
        return TransportResponse(
            content=f"ok:{req.question_id}",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
        )

    transport = FakeModelTransport(handler=_slow_handler)
    ledger = tmp_path / "runs" / "run_max_calls" / "audit.jsonl"
    gw = ModelGateway(
        config=cfg,
        transport=transport,
        run_id="run_max_calls",
        ledger_path=ledger,
        max_concurrency=4,
        max_calls=3,
    )

    successes: list[str] = []
    budget_errors: list[BudgetExceededError] = []
    res_lock = threading.Lock()

    def _worker(idx: int) -> None:
        try:
            resp = gw.invoke(
                model_role=ModelRole.TEXT_REASON,
                system_prompt="sys",
                user_prompt=f"doc_1 q{idx}",
                stage="stage2_extract",
                document_key="doc_1",
                question_id=f"q{idx}",
            )
            with res_lock:
                successes.append(resp.content)
        except BudgetExceededError as exc:
            with res_lock:
                budget_errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(8)))

    assert len(successes) == 3
    assert len(budget_errors) == 5
    assert all(err.reason == "max_calls" for err in budget_errors)
    assert transport.count_calls() == 3
    assert gw.calls_used == 3
    assert gw.is_budget_exceeded is True
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 3


def test_gateway_budget_max_cost_cny_stops_subsequent_calls(tmp_path: Path) -> None:
    cfg = load_config(env={"TTR_WORK_DIR": str(tmp_path / "work")})
    # qwen-max: 0.0024/1k input + 0.0096/1k output -> 1000 input + 1000 output = 0.012 CNY per call
    transport = FakeModelTransport(
        handler=lambda req: TransportResponse(
            content="ans",
            prompt_tokens=1000,
            completion_tokens=1000,
            total_tokens=2000,
        )
    )
    gw = ModelGateway(
        config=cfg,
        transport=transport,
        run_id="run_max_cost",
        ledger_path=tmp_path / "runs" / "run_max_cost" / "audit.jsonl",
        max_cost_cny=0.02,
    )

    gw.invoke(
        model_role=ModelRole.TEXT_REASON,
        system_prompt="sys",
        user_prompt="q1",
        stage="stage2_extract",
        question_id="q1",
    )
    gw.invoke(
        model_role=ModelRole.TEXT_REASON,
        system_prompt="sys",
        user_prompt="q2",
        stage="stage2_extract",
        question_id="q2",
    )

    with pytest.raises(BudgetExceededError) as exc_info:
        gw.invoke(
            model_role=ModelRole.TEXT_REASON,
            system_prompt="sys",
            user_prompt="q3",
            stage="stage2_extract",
            question_id="q3",
        )

    assert exc_info.value.reason == "max_cost_cny"
    assert exc_info.value.cost_cny_used == pytest.approx(0.024)
    assert transport.count_calls() == 2
    assert gw.cost_cny_used == pytest.approx(0.024)


def test_gateway_retries_respect_max_calls_budget(tmp_path: Path) -> None:
    cfg = load_config(env={"TTR_WORK_DIR": str(tmp_path / "work")})
    sleeps: list[float] = []

    def _handler(req: TransportRequest) -> TransportResponse:
        raise TransientTransportError("temporary 429", status_code=429)

    transport = FakeModelTransport(handler=_handler)
    gw = ModelGateway(
        config=cfg,
        transport=transport,
        run_id="run_retry_budget",
        ledger_path=tmp_path / "runs" / "run_retry_budget" / "audit.jsonl",
        max_retries=5,
        max_calls=2,
        retry_base_delay_seconds=0.1,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(BudgetExceededError) as exc_info:
        gw.invoke(
            model_role=ModelRole.TEXT_REASON,
            system_prompt="sys",
            user_prompt="q1",
            stage="stage2_extract",
            question_id="q1",
        )

    assert exc_info.value.reason == "max_calls"
    assert transport.count_calls() == 2
    assert gw.calls_used == 2
    assert sleeps == [0.1]


def test_concurrent_optional_votes_share_remaining_cny_and_cap_output_tokens(
    tmp_path: Path,
) -> None:
    def consume_allowance(request: TransportRequest) -> TransportResponse:
        time.sleep(0.01)
        return TransportResponse(
            content="42", prompt_tokens=60, completion_tokens=request.max_tokens
        )

    transport = FakeModelTransport(handler=consume_allowance)
    gw = ModelGateway(
        config=load_config(env={}),
        transport=transport,
        run_id="vote-budget",
        ledger_path=tmp_path / "ledger.jsonl",
        max_cost_cny=0.001,
    )

    def vote(_: int) -> bool:
        try:
            gw.invoke(
                model_role=ModelRole.TEXT_REASON,
                system_prompt="s",
                user_prompt="q",
                stage="vote",
                optional=True,
            )
            return True
        except BudgetExceededError as exc:
            assert exc.reason == "max_cost_cny"
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(vote, range(2))) == 1
    assert 0 < transport.requests[0].max_tokens < 4096
    assert gw.cost_cny_used <= 0.001
    assert not gw.is_budget_exceeded
