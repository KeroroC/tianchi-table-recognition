"""Layer 6 routing through the CLI, real checkpoints and the model transport seam."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.fakes import FakeModelTransport
from tests.fixtures_factory import (
    SyntheticQuestionRow,
    create_synthetic_image,
    synthetic_grid,
    write_questions_workbook,
)
from tianchi_table_recognition.cli import EXIT_ERROR, EXIT_OK, main
from tianchi_table_recognition.gateway import TransportRequest, TransportResponse
from tianchi_table_recognition.models import ModelRole
from tianchi_table_recognition.run_store import RunStore


def run_question(
    directory: Path,
    answers: Sequence[str],
    *,
    question: str = "What is the entry?",
    fmt: str = "string",
    question_type: str = "extract",
    column: str = "Entry",
    uncertain: bool = False,
    flags: Sequence[str] = (),
    run_id: str = "test",
    expected_exit: int = EXIT_OK,
) -> tuple[RunStore, FakeModelTransport]:
    filename = "private-source.png"
    create_synthetic_image(directory / filename)
    write_questions_workbook(
        directory / "tests.xlsx",
        [SyntheticQuestionRow("q", filename, question_type, question, None, fmt)],
    )
    table = synthetic_grid([[column], ["123"]])
    if uncertain:
        table.cells[1] = table.cells[1].model_copy(update={"uncertain": True})
    samples = iter(answers)

    def handle(req: TransportRequest) -> TransportResponse:
        if req.model_role == ModelRole.VISION_EXTRACT:
            content = json.dumps({"tables": [table.model_dump()]})
        else:
            content = next(samples)
        return TransportResponse(content=content, prompt_tokens=100, completion_tokens=10)

    transport = FakeModelTransport(handler=handle)
    work = directory / "work"
    assert (
        main(
            [
                "run",
                "--dataset-dir",
                str(directory),
                "--work-dir",
                str(work),
                "--run-id",
                run_id,
                "--no-export",
                *flags,
            ],
            transport=transport,
        )
        == expected_exit
    )
    transport.assert_no_filename_leak([filename])
    return RunStore(work / "runs" / run_id), transport


def test_high_confidence_records_reasons_and_skips_sampling(tmp_path: Path) -> None:
    store, transport = run_question(tmp_path, ["123"], flags=["--verification-mode", "sample"])
    result = store.load_results()["q"]
    assert result.answer == "123"
    assert result.confidence is not None
    assert result.confidence.level == "high"
    assert result.confidence.reasons
    assert result.confidence.uncertain_cell_ratio == 0
    assert transport.count_calls() == 2


def test_high_risk_number_is_corrected_by_independent_samples(tmp_path: Path) -> None:
    store, transport = run_question(
        tmp_path,
        ["99", "1,234.00", "１２３４"],
        question="What is the total amount?",
        fmt="number",
        flags=["--verification-mode", "sample"],
    )
    result = store.load_results()["q"]
    assert result.answer == "1234"
    assert result.confidence is not None
    assert result.confidence.level == "medium"
    assert "high_risk_number" in result.confidence.reasons
    assert result.confidence.majority is True
    assert result.confidence.additional_samples == 2
    assert all(r.temperature > 0 for r in transport.requests[-2:])


@pytest.mark.parametrize(
    ("fmt", "primary", "verifier", "third", "expected"),
    [
        ("json", '{"b":false}', '{"b":1,"a":[2]}', '{"a":[2.0],"b":1.0}', '{"b":1,"a":[2]}'),
        ("json_array", "[false]", "[1]", "[1.0]", "[1]"),
        ("string", "wrong", "City（A）， East", "City(A),  East", "City（A）， East"),
    ],
)
def test_cross_model_votes_by_format_equivalence(
    tmp_path: Path,
    fmt: str,
    primary: str,
    verifier: str,
    third: str,
    expected: str,
) -> None:
    store, transport = run_question(
        tmp_path,
        [primary, verifier, third],
        fmt=fmt,
        uncertain=True,
        flags=["--verification-mode", "cross-model"],
    )
    result = store.load_results()["q"]
    assert result.answer == expected
    assert result.confidence is not None
    assert result.confidence.level == "low"
    assert result.confidence.uncertain_cell_ratio == 0.5
    assert result.confidence.majority
    assert {req.model_id for req in transport.requests if req.question_id} == {
        "qwen-vl-max",
        "qwen-max",
    }


@pytest.mark.parametrize(("preference", "expected"), [("primary", "【A】"), ("verifier", "[A]")])
def test_disagreement_records_warning_and_uses_configured_valid_ballot(
    tmp_path: Path,
    preference: str,
    expected: str,
) -> None:
    store, _ = run_question(
        tmp_path,
        ["【A】", "[A]", "A"],
        uncertain=True,
        flags=["--verification-mode", "cross-model", "--vote-fallback", preference],
    )
    result = store.load_results()["q"]
    assert result.answer == expected
    assert result.confidence is not None
    assert result.confidence.majority is False
    assert result.confidence.warning == "low_self_consistency"


@pytest.mark.parametrize(
    ("limit", "value", "extra_samples", "reason"),
    [
        ("--max-calls", "2", 0, "max_calls"),
        ("--max-calls", "3", 1, "max_calls"),
        ("--max-cost-cny", "0.000726", 0, "max_cost_cny"),
        ("--max-cost-cny", "0.000727", 0, "max_cost_cny"),
    ],
)
def test_budget_stops_optional_samples_and_commits_answer(
    tmp_path: Path,
    limit: str,
    value: str,
    extra_samples: int,
    reason: str,
) -> None:
    store, transport = run_question(
        tmp_path,
        ["123", "456"],
        uncertain=True,
        flags=["--verification-mode", "sample", limit, value],
    )
    result = store.load_results()["q"]
    assert result.answer == "123"
    assert result.confidence is not None
    assert result.confidence.budget_stop == reason
    assert result.confidence.additional_samples == extra_samples
    assert result.confidence.majority is (False if extra_samples else None)
    assert transport.count_calls() == 2 + extra_samples


def test_reports_compare_verification_coverage_consensus_and_cost(tmp_path: Path) -> None:
    baseline, _ = run_question(tmp_path / "baseline", ["99"], uncertain=True)
    voted, _ = run_question(
        tmp_path / "candidate",
        ["99", "123", "123"],
        uncertain=True,
        flags=["--verification-mode", "sample"],
    )
    before = json.loads(baseline.health_report_json_path.read_text())["confidence_routing"]
    after = json.loads(voted.health_report_json_path.read_text())["confidence_routing"]
    assert before["by_level"] == after["by_level"] == {"high": 0, "medium": 0, "low": 1}
    assert before["trigger_rate"] == 0 and before["self_consistency_rate"] is None
    assert after["trigger_rate"] == after["self_consistency_rate"] == 1
    assert "1/1" in voted.health_report_md_path.read_text().split("## Confidence Routing")[1]
    diff = tmp_path / "diff.json"
    args = ["compare", str(baseline.run_dir), str(voted.run_dir), "--output", str(diff)]
    assert main([*args, "--format", "json"]) == EXIT_OK
    comparison = json.loads(diff.read_text())
    assert comparison["confidence_counts"]["low"]["delta"] == 0
    assert comparison["verification_trigger_rate"]["delta"] == 1
    assert comparison["vote_self_consistency_rate"]["run_b"] == 1
    assert comparison["total_calls"]["delta"] == 2
    assert comparison["estimated_cost_cny"]["delta"] == 0.000672
    assert main(args) == EXIT_OK
    assert "| Verification Trigger Rate | 0.00% | 100.00%" in diff.read_text()


def test_missing_extraction_records_low_confidence_without_voting(tmp_path: Path) -> None:
    store, transport = run_question(
        tmp_path,
        [],
        flags=["--stage", "stage2", "--verification-mode", "sample"],
        expected_exit=EXIT_ERROR,
    )
    result = store.load_results()["q"]
    assert result.status == "failed"
    assert result.confidence is not None and result.confidence.level == "low"
    assert "missing_stage1_evidence" in result.confidence.reasons
    assert transport.count_calls() == 0


def test_unusable_verifier_ballots_preserve_valid_json(tmp_path: Path) -> None:
    store, transport = run_question(
        tmp_path,
        ['{"n":1}', '{"n":NaN}', "???"],
        uncertain=True,
        fmt="json",
        flags=["--verification-mode", "cross-model", "--vote-fallback", "verifier"],
    )
    result = store.load_results()["q"]
    assert result.answer == '{"n":1}'
    assert result.confidence is not None and result.confidence.warning == "low_self_consistency"
    assert transport.count_calls() == 4


@pytest.mark.parametrize(
    ("verifiers", "expected", "consensus"),
    [
        (["100", "100"], "101", False),
        (["RESULT = int(TABLES[0]['cells'][1]['text']) * 2", "RESULT = 123 + 123"], "246", True),
    ],
)
def test_thinking_votes_require_successful_sandbox_calculations(
    tmp_path: Path,
    verifiers: list[str],
    expected: str,
    consensus: bool,
) -> None:
    store, transport = run_question(
        tmp_path,
        ["RESULT = 101", *verifiers],
        question_type="thinking",
        fmt="number",
        flags=["--verification-mode", "cross-model"],
    )
    result = store.load_results()["q"]
    assert result.answer == expected
    assert result.confidence is not None and result.confidence.majority is consensus
    assert transport.count_calls() == 4


def test_votes_compare_number_magnitude_and_currency(tmp_path: Path) -> None:
    store, _ = run_question(
        tmp_path,
        ["10000元", "1万元", "1元"],
        fmt="number",
        question="总额是多少？",
        flags=["--verification-mode", "sample"],
    )
    result = store.load_results()["q"]
    assert result.answer == "10000"
    assert result.confidence is not None and result.confidence.majority is True


def test_precision_of_json_numbers_survives_validation_and_voting(tmp_path: Path) -> None:
    store, _ = run_question(
        tmp_path,
        ['{"n":0}', '{"n":9007199254740992.0}', '{"n":9007199254740993.0}'],
        fmt="json",
        uncertain=True,
        flags=["--verification-mode", "sample"],
    )
    result = store.load_results()["q"]
    assert result.answer == '{"n":0}'
    assert result.confidence is not None and result.confidence.majority is False


@pytest.mark.parametrize(("primary", "column"), [("$123", "Entry"), ("123", "Revenue")])
def test_risk_assessment_retains_currency_and_column_evidence(
    tmp_path: Path,
    primary: str,
    column: str,
) -> None:
    store, _ = run_question(
        tmp_path,
        [primary, "124", "124"],
        column=column,
        fmt="number",
        flags=["--verification-mode", "sample"],
    )
    assert store.load_results()["q"].answer == "124"


@pytest.mark.parametrize(("preference", "expected"), [("primary", "7"), ("verifier", "6")])
def test_structure_votes_use_original_pages_and_configured_visual_roles(
    tmp_path: Path,
    preference: str,
    expected: str,
) -> None:
    store, transport = run_question(
        tmp_path,
        ["7", "6", "5"],
        question="How many rows?",
        question_type="structure",
        fmt="number",
        uncertain=True,
        flags=["--verification-mode", "cross-model", "--vote-fallback", preference],
    )
    requests = [r for r in transport.requests if r.question_id == "q"]
    assert len(requests) == 3
    assert requests[0].images and all(r.images == requests[0].images for r in requests[1:])
    assert len({r.model_id for r in requests}) == 2
    result = store.load_results()["q"]
    assert result.answer == expected and result.vision_verified
    assert result.confidence is not None and result.confidence.warning == "low_self_consistency"


def test_incompatible_cross_model_roles_only_block_stage2_and_preserve_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TTR_MODEL_VISION_VERIFY", "qwen-max")
    store, transport = run_question(
        tmp_path,
        [],
        flags=["--stage", "stage1", "--verification-mode", "cross-model"],
    )
    meta = store.load_meta()
    assert meta is not None and meta["status"] == "stage1_completed"
    args = [
        "run",
        "--dataset-dir",
        str(tmp_path),
        "--work-dir",
        str(tmp_path / "work"),
        "--run-id",
        "test",
        "--stage",
        "stage2",
        "--verification-mode",
        "cross-model",
    ]
    assert main(args, transport=transport) == EXIT_ERROR
    assert store.load_meta() == meta
    assert transport.count_calls() == 1


@pytest.mark.parametrize(
    ("column", "question", "votes", "expected"),
    [
        ("Revenue (元)", "What is the entry?", ["99元", "1万元", "10000元"], "10000"),
        ("Revenue (元)", "What is the entry?", ["99元", "10000元", "1万元"], "10000"),
        ("Entry", "请以元计", ["99元", "1万元", "10000元"], "10000"),
        ("Entry", "总额是多少（单位：元）？", ["99元", "1万元", "10000元"], "10000"),
        ("Revenue (USD)", "What is the entry?", ["99", "$123", "123"], "123"),
        (
            "Revenue (万元)",
            "保留两位小数",
            ["99", "123456789012345678901234567890万元", "1234567890123456789012345678900000元"],
            "123456789012345678901234567890.00",
        ),
        ("Entry", "What is the entry?", ["RMB123", "124", "124"], "124"),
        ("Entry", "What is the entry?", ["CNY123", "124", "124"], "124"),
        ("Entry", "What is the entry?", ["USD123", "124", "124"], "124"),
    ],
)
def test_amount_votes_use_consistent_submission_units(
    tmp_path: Path,
    column: str,
    question: str,
    votes: list[str],
    expected: str,
) -> None:
    store, _ = run_question(
        tmp_path,
        votes,
        column=column,
        question=question,
        fmt="number",
        flags=["--verification-mode", "sample"],
    )
    result = store.load_results()["q"]
    assert result.answer == expected
    assert result.confidence is not None and result.confidence.majority is True


def test_different_currencies_do_not_form_a_majority(tmp_path: Path) -> None:
    store, _ = run_question(
        tmp_path,
        ["99", "CNY123", "USD123"],
        column="Revenue (元)",
        fmt="number",
        flags=["--verification-mode", "sample"],
    )
    result = store.load_results()["q"]
    assert result.answer == "99"
    assert result.confidence is not None and result.confidence.majority is False
