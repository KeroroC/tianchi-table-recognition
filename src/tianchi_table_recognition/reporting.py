"""Offline unsupervised Health Report generation and cross-Run comparison."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tianchi_table_recognition.io_utils import atomic_write_text
from tianchi_table_recognition.models import (
    AnswerFormat,
    ConfidenceLevel,
    ModelRole,
    NormalizationWarning,
    QuestionResult,
    QuestionType,
    RunStage,
    RunStatus,
    SolverPath,
)
from tianchi_table_recognition.run_store import RunStore, RunUsage
from tianchi_table_recognition.validator import validate_submission_answer


class FormatValidityStats(BaseModel):
    """Strict Answer Validator pass/fail counts for an answer format."""

    model_config = ConfigDict(frozen=True)

    total: int = 0
    valid: int = 0
    invalid: int = 0
    pass_rate: float | None = None


class QuestionTypeStats(BaseModel):
    """Completion statistics for a single QuestionType."""

    model_config = ConfigDict(frozen=True)

    total: int = 0
    completed: int = 0
    failed: int = 0
    completion_rate: float | None = None


class FailedQuestionItem(BaseModel):
    """Details of a failed or strictly invalid QuestionResult (without raw filenames)."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    document_key: str
    question_type: QuestionType
    answer_format: AnswerFormat
    error: str | None = None
    validation_errors: list[str] = Field(default_factory=list)


class ModelRoleUsage(BaseModel):
    """Aggregated audit-ledger usage and cost for a logical Model Role."""

    model_config = ConfigDict(frozen=True)

    model_role: str
    model_ids: list[str] = Field(default_factory=list)
    calls: int = 0
    ok_calls: int = 0
    error_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_cny: float = 0.0


class TokenUsageSummary(BaseModel):
    """Aggregated token spend and estimated CNY cost across a Run."""

    model_config = ConfigDict(frozen=True)

    total_calls: int = 0
    unlogged_calls: int = 0
    unlogged_cost_cny: float = 0.0
    ok_calls: int = 0
    error_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_cny: float = 0.0
    by_model_role: dict[str, ModelRoleUsage] = Field(default_factory=dict)


class LocalRerecognitionMetrics(BaseModel):
    """Metrics for Layer 4 bbox-driven 2x/4x local visual re-recognition."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    evaluated_count: int | None = None
    triggered_count: int | None = None
    trigger_rate: float | None = None
    total_attempts: int | None = None
    corrected_count: int | None = None
    correction_rate: float | None = None
    skipped_count: int | None = None


class SubtotalCheckMetrics(BaseModel):
    """Consistency of distinct numeric tables before and after local re-recognition."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    checked_count: int | None = None
    initial_passed_count: int | None = None
    initial_pass_rate: float | None = None
    repaired_count: int | None = None
    passed_count: int | None = None
    failed_count: int | None = None
    pass_rate: float | None = None


class ConfidenceMetrics(BaseModel):
    """Trigger rate among graded questions and majority rate among sampled questions."""

    model_config = ConfigDict(frozen=True)

    by_level: dict[ConfidenceLevel, int] = Field(
        default_factory=lambda: dict.fromkeys(ConfidenceLevel, 0)
    )
    graded_count: int = 0
    triggered_count: int = 0
    consensus_count: int = 0
    trigger_rate: float | None = None
    self_consistency_rate: float | None = None


class HealthReport(BaseModel):
    """Automated unsupervised quality and cost summary for a Run."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    run_id: str
    generated_at: str
    status: str
    stage: str
    is_subset: bool
    selected_ids: list[str] | None = None
    budget_exceeded_reason: str | None = None
    total_questions: int
    evaluated_count: int
    completed_count: int
    failed_count: int
    pending_count: int
    pending_question_ids: list[str] = Field(default_factory=list)
    completion_rate: float
    failed_questions: list[FailedQuestionItem] = Field(default_factory=list)
    format_validity: dict[str, FormatValidityStats]
    strict_json_validity: FormatValidityStats
    json_repaired_count: int = 0
    by_question_type: dict[str, QuestionTypeStats]
    normalization_warning_count: int = 0
    normalization_warnings: list[NormalizationWarning] = Field(default_factory=list)
    thinking_question_count: int = 0
    fallback_no_python_count: int = 0
    fallback_no_python_rate: float = 0.0
    fallback_no_python_overall_rate: float = 0.0
    fallback_no_python_ids: list[str] = Field(default_factory=list)
    solver_path_counts: dict[str, int] = Field(default_factory=dict)
    vision_verified_count: int = 0
    local_rerecognition: LocalRerecognitionMetrics = Field(
        default_factory=LocalRerecognitionMetrics
    )
    subtotal_check: SubtotalCheckMetrics = Field(default_factory=SubtotalCheckMetrics)
    confidence_routing: ConfidenceMetrics = Field(default_factory=ConfidenceMetrics)
    token_usage: TokenUsageSummary


class HealthReportPaths(BaseModel):
    """Paths to generated JSON and Markdown Health Reports alongside the report model."""

    model_config = ConfigDict(frozen=True)

    json_path: Path
    md_path: Path
    report: HealthReport


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _strict_validation_errors(result: QuestionResult) -> list[str]:
    errors = list(result.validation_errors)
    if result.status == "ok" and result.answer is not None:
        for err in validate_submission_answer(result.answer_format, str(result.answer)):
            if err not in errors:
                errors.append(err)
    return errors


def _is_strictly_valid(result: QuestionResult, errors: list[str]) -> bool:
    return result.status == "ok" and result.answer is not None and not errors


def _parse_rate_slot[ModelT: BaseModel](
    raw: Any,
    model_cls: type[ModelT],
    *,
    num_field: str,
    denom_field: str,
    rate_field: str,
) -> ModelT:
    if not isinstance(raw, Mapping):
        return model_cls()
    metrics = model_cls.model_validate(dict(raw))
    numerator = getattr(metrics, num_field)
    denominator = getattr(metrics, denom_field)
    if (
        getattr(metrics, rate_field) is None
        and denominator is not None
        and denominator > 0
        and numerator is not None
    ):
        return metrics.model_copy(update={rate_field: _safe_rate(numerator, denominator)})
    return metrics


def _parse_local_rerecognition(raw: Any) -> LocalRerecognitionMetrics:
    metrics = _parse_rate_slot(
        raw,
        LocalRerecognitionMetrics,
        num_field="triggered_count",
        denom_field="evaluated_count",
        rate_field="trigger_rate",
    )
    if (
        metrics.correction_rate is None
        and metrics.triggered_count is not None
        and metrics.triggered_count > 0
        and metrics.corrected_count is not None
    ):
        return metrics.model_copy(
            update={"correction_rate": _safe_rate(metrics.corrected_count, metrics.triggered_count)}
        )
    return metrics


def summarize_local_rerecognition(
    results: Sequence[QuestionResult],
) -> LocalRerecognitionMetrics:
    """Aggregate Layer 4 local re-recognition metrics from QuestionResult records."""
    evaluated_count = len(results)
    triggered_count = sum(1 for r in results if r.local_rerecognition_attempts > 0)
    total_attempts = sum(r.local_rerecognition_attempts for r in results)
    corrected_count = sum(1 for r in results if r.local_rerecognition_corrected)
    skipped_count = sum(1 for r in results if r.local_rerecognition_skip_reason is not None)
    return LocalRerecognitionMetrics(
        enabled=True,
        evaluated_count=evaluated_count,
        triggered_count=triggered_count,
        trigger_rate=_safe_rate(triggered_count, evaluated_count),
        total_attempts=total_attempts,
        corrected_count=corrected_count,
        correction_rate=_safe_rate(corrected_count, triggered_count),
        skipped_count=skipped_count,
    )


def _parse_subtotal_check(raw: Any) -> SubtotalCheckMetrics:
    return _parse_rate_slot(
        raw,
        SubtotalCheckMetrics,
        num_field="passed_count",
        denom_field="checked_count",
        rate_field="pass_rate",
    )


def _summarize_subtotals(results: Sequence[QuestionResult]) -> SubtotalCheckMetrics:
    # Count a table once. Every question-local view must balance for a table to pass.
    checked: set[tuple[str, int, str]] = set()
    initial_failures: set[tuple[str, int, str]] = set()
    final_failures: set[tuple[str, int, str]] = set()
    for result in results:
        for check in result.subtotal_checks:
            key = (result.document_key, check.page_index, check.table_id)
            checked.add(key)
            if not check.initial_passed:
                initial_failures.add(key)
            if not check.final_passed:
                final_failures.add(key)
    total = len(checked)
    initial_passed = total - len(initial_failures)
    final_passed = total - len(final_failures)
    return SubtotalCheckMetrics(
        enabled=True,
        checked_count=total,
        initial_passed_count=initial_passed,
        initial_pass_rate=_safe_rate(initial_passed, total),
        repaired_count=len(initial_failures - final_failures),
        passed_count=final_passed,
        failed_count=len(final_failures),
        pass_rate=_safe_rate(final_passed, total),
    )


@dataclass
class _RoleUsageAccumulator:
    model_ids: set[str]
    calls: int = 0
    ok_calls: int = 0
    error_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_cny: float = 0.0

    @classmethod
    def create(cls) -> _RoleUsageAccumulator:
        return cls(model_ids=set())


def _aggregate_token_usage(
    ledger_entries: list[dict[str, Any]], meta: Mapping[str, Any]
) -> TokenUsageSummary:
    role_acc: dict[str, _RoleUsageAccumulator] = {
        role.value: _RoleUsageAccumulator.create() for role in ModelRole
    }

    ok_calls = 0
    error_calls = 0
    total_prompt = 0
    total_completion = 0
    total_tokens_sum = 0

    for entry in ledger_entries:
        role_raw = str(entry.get("model_role") or "unknown")
        bucket = role_acc.get(role_raw)
        if bucket is None:
            bucket = _RoleUsageAccumulator.create()
            role_acc[role_raw] = bucket

        model_id = entry.get("model_id")
        if isinstance(model_id, str) and model_id:
            bucket.model_ids.add(model_id)

        prompt_tok = int(entry.get("prompt_tokens") or 0)
        completion_tok = int(entry.get("completion_tokens") or 0)
        entry_total_tok = int(entry.get("total_tokens") or 0)
        if entry_total_tok == 0 and (prompt_tok > 0 or completion_tok > 0):
            entry_total_tok = prompt_tok + completion_tok
        cost_cny = float(entry.get("estimated_cost_cny") or 0.0)
        is_ok = str(entry.get("status") or "ok") == "ok"

        bucket.calls += 1
        if is_ok:
            bucket.ok_calls += 1
            ok_calls += 1
        else:
            bucket.error_calls += 1
            error_calls += 1

        bucket.prompt_tokens += prompt_tok
        bucket.completion_tokens += completion_tok
        bucket.total_tokens += entry_total_tok
        bucket.estimated_cost_cny += cost_cny

        total_prompt += prompt_tok
        total_completion += completion_tok
        total_tokens_sum += entry_total_tok

    by_role = {
        role_name: ModelRoleUsage(
            model_role=role_name,
            model_ids=sorted(data.model_ids),
            calls=data.calls,
            ok_calls=data.ok_calls,
            error_calls=data.error_calls,
            prompt_tokens=data.prompt_tokens,
            completion_tokens=data.completion_tokens,
            total_tokens=data.total_tokens,
            estimated_cost_cny=round(data.estimated_cost_cny, 8),
        )
        for role_name, data in role_acc.items()
    }

    usage = RunUsage.from_ledger(meta, ledger_entries)
    return TokenUsageSummary(
        total_calls=usage.calls_used,
        unlogged_calls=usage.unlogged_calls,
        unlogged_cost_cny=usage.unlogged_cost_cny,
        ok_calls=ok_calls,
        error_calls=error_calls,
        prompt_tokens=total_prompt,
        completion_tokens=total_completion,
        total_tokens=total_tokens_sum,
        estimated_cost_cny=usage.cost_cny_used,
        by_model_role=by_role,
    )


@dataclass
class _PassFailCounter:
    total: int = 0
    valid: int = 0

    def record(self, *, is_valid: bool) -> None:
        self.total += 1
        if is_valid:
            self.valid += 1


def build_health_report(store: RunStore) -> HealthReport:
    """Build an unsupervised HealthReport from persisted Run artifacts without raw filenames."""
    if not store.exists():
        raise FileNotFoundError(f"Run state not found in directory: {store.run_dir}")

    meta = store.load_meta() or {}
    results_by_id = store.load_results()
    ledger_entries = store.load_ledger_entries()

    run_id = str(meta.get("run_id") or store.run_dir.name)
    status = str(meta.get("status") or RunStatus.COMPLETED.value)
    stage = str(meta.get("stage") or RunStage.ALL.value)
    raw_selected = meta.get("selected_ids")
    selected_ids = [str(item) for item in raw_selected] if isinstance(raw_selected, list) else None
    is_subset = bool(selected_ids)
    budget_reason_raw = meta.get("budget_exceeded_reason")
    budget_exceeded_reason = str(budget_reason_raw) if budget_reason_raw else None

    total_questions = max(int(meta.get("question_count") or 0), len(results_by_id))
    evaluated_count = len(results_by_id)

    raw_pending = meta.get("pending_question_ids")
    pending_question_ids = (
        [str(qid) for qid in raw_pending if str(qid) not in results_by_id]
        if isinstance(raw_pending, list)
        else []
    )
    pending_count = max(total_questions - evaluated_count, len(pending_question_ids))

    raw_warnings = meta.get("normalization_warnings") or []
    normalization_warnings = [
        NormalizationWarning.model_validate(item)
        for item in raw_warnings
        if isinstance(item, Mapping)
    ]

    format_counts: dict[AnswerFormat, _PassFailCounter] = {
        fmt: _PassFailCounter() for fmt in AnswerFormat
    }
    qtype_counts: dict[QuestionType, _PassFailCounter] = {
        qt: _PassFailCounter() for qt in QuestionType
    }
    failed_questions: list[FailedQuestionItem] = []
    solver_path_counts: dict[str, int] = {}
    fallback_no_python_ids: list[str] = []

    completed_count = 0
    failed_count = 0
    json_repaired_count = 0
    vision_verified_count = 0

    confidence_counts = dict.fromkeys(ConfidenceLevel, 0)
    sampled_count = 0
    consensus_count = 0
    for qid, res in results_by_id.items():
        if res.confidence is not None:
            confidence_counts[res.confidence.level] += 1
            sampled_count += res.confidence.additional_samples > 0
            consensus_count += res.confidence.majority is True
        errors = _strict_validation_errors(res)
        valid = _is_strictly_valid(res, errors)

        format_counts[res.answer_format].record(is_valid=valid)
        qtype_counts[res.question_type].record(is_valid=valid)

        if valid:
            completed_count += 1
        else:
            failed_count += 1
            failed_questions.append(
                FailedQuestionItem(
                    question_id=qid,
                    document_key=res.document_key,
                    question_type=res.question_type,
                    answer_format=res.answer_format,
                    error=res.error,
                    validation_errors=errors,
                )
            )

        if res.json_repaired:
            json_repaired_count += 1
        if res.solver_path is not None:
            key = res.solver_path.value
            solver_path_counts[key] = solver_path_counts.get(key, 0) + 1
        if res.fallback_no_python or res.solver_path == SolverPath.FALLBACK_NO_PYTHON:
            fallback_no_python_ids.append(qid)
        if res.vision_verified:
            vision_verified_count += 1

    format_validity = {
        fmt.value: FormatValidityStats(
            total=ctr.total,
            valid=ctr.valid,
            invalid=ctr.total - ctr.valid,
            pass_rate=_safe_rate(ctr.valid, ctr.total),
        )
        for fmt, ctr in format_counts.items()
    }

    json_total = (
        format_counts[AnswerFormat.JSON].total + format_counts[AnswerFormat.JSON_ARRAY].total
    )
    json_valid = (
        format_counts[AnswerFormat.JSON].valid + format_counts[AnswerFormat.JSON_ARRAY].valid
    )
    strict_json_validity = FormatValidityStats(
        total=json_total,
        valid=json_valid,
        invalid=json_total - json_valid,
        pass_rate=_safe_rate(json_valid, json_total),
    )

    by_question_type = {
        qt.value: QuestionTypeStats(
            total=ctr.total,
            completed=ctr.valid,
            failed=ctr.total - ctr.valid,
            completion_rate=_safe_rate(ctr.valid, ctr.total),
        )
        for qt, ctr in qtype_counts.items()
    }

    thinking_question_count = qtype_counts[QuestionType.THINKING].total
    fallback_count = len(fallback_no_python_ids)
    thinking_denom = max(thinking_question_count, fallback_count)
    fallback_rate = _safe_rate(fallback_count, thinking_denom) or 0.0
    fallback_overall_rate = _safe_rate(fallback_count, evaluated_count) or 0.0
    completion_rate = _safe_rate(completed_count, total_questions) or 0.0

    raw_lr = meta.get("local_rerecognition")
    if isinstance(raw_lr, Mapping):
        local_rerecognition = _parse_local_rerecognition(raw_lr)
    else:
        stage2_opts = meta.get("stage2_options")
        lr_enabled_in_meta = isinstance(stage2_opts, Mapping) and bool(
            stage2_opts.get("enable_local_rerecognition")
        )
        has_lr_activity = any(
            res.local_rerecognition_attempts > 0 or res.local_rerecognition_skip_reason is not None
            for res in results_by_id.values()
        )
        if lr_enabled_in_meta or has_lr_activity:
            local_rerecognition = summarize_local_rerecognition(list(results_by_id.values()))
        else:
            local_rerecognition = LocalRerecognitionMetrics()

    stage2_options = meta.get("stage2_options")
    if (isinstance(stage2_options, Mapping) and stage2_options.get("subtotal_check")) or any(
        res.subtotal_checks for res in results_by_id.values()
    ):
        subtotal_check = _summarize_subtotals(list(results_by_id.values()))
    else:
        subtotal_check = _parse_subtotal_check(meta.get("subtotal_check"))

    graded_count = sum(confidence_counts.values())
    return HealthReport(
        run_id=run_id,
        generated_at=datetime.now(UTC).isoformat(),
        status=status,
        stage=stage,
        is_subset=is_subset,
        selected_ids=selected_ids,
        budget_exceeded_reason=budget_exceeded_reason,
        total_questions=total_questions,
        evaluated_count=evaluated_count,
        completed_count=completed_count,
        failed_count=failed_count,
        pending_count=pending_count,
        pending_question_ids=pending_question_ids,
        completion_rate=completion_rate,
        failed_questions=failed_questions,
        format_validity=format_validity,
        strict_json_validity=strict_json_validity,
        json_repaired_count=json_repaired_count,
        by_question_type=by_question_type,
        normalization_warning_count=len(normalization_warnings),
        normalization_warnings=normalization_warnings,
        thinking_question_count=thinking_question_count,
        fallback_no_python_count=fallback_count,
        fallback_no_python_rate=fallback_rate,
        fallback_no_python_overall_rate=fallback_overall_rate,
        fallback_no_python_ids=fallback_no_python_ids,
        solver_path_counts=dict(sorted(solver_path_counts.items())),
        vision_verified_count=vision_verified_count,
        local_rerecognition=local_rerecognition,
        subtotal_check=subtotal_check,
        confidence_routing=ConfidenceMetrics(
            by_level=confidence_counts,
            graded_count=graded_count,
            triggered_count=sampled_count,
            consensus_count=consensus_count,
            trigger_rate=_safe_rate(sampled_count, graded_count),
            self_consistency_rate=_safe_rate(consensus_count, sampled_count),
        ),
        token_usage=_aggregate_token_usage(ledger_entries, meta),
    )


def _fmt_pct(rate: float | None) -> str:
    if rate is None:
        return "N/A"
    return f"{rate * 100:.2f}%"


def _md_escape(text: str | None) -> str:
    if not text:
        return "-"
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def render_health_report_markdown(report: HealthReport) -> str:
    """Render a HealthReport into human-readable GitHub-flavored Markdown."""
    lines: list[str] = [
        f"# Health Report: {report.run_id}",
        "",
        f"- Generated at: `{report.generated_at}`",
        f"- Status: `{report.status}` (stage: `{report.stage}`, subset: `{report.is_subset}`)",
    ]
    if report.budget_exceeded_reason:
        lines.append(f"- Budget halt reason: `{report.budget_exceeded_reason}`")
    lines.extend(
        [
            "",
            "## Run Overview",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Total Questions | {report.total_questions} |",
            f"| Evaluated | {report.evaluated_count} |",
            f"| Completed (Strict Valid) | {report.completed_count} |",
            f"| Failed / Invalid | {report.failed_count} |",
            f"| Pending | {report.pending_count} |",
            f"| Completion Rate | {_fmt_pct(report.completion_rate)} |",
            "",
            "## Answer Format Strict Validity",
            "",
            "| Answer Format | Total | Valid | Invalid | Pass Rate |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for fmt_name, stats in report.format_validity.items():
        lines.append(
            f"| `{fmt_name}` | {stats.total} | {stats.valid} | {stats.invalid} | "
            f"{_fmt_pct(stats.pass_rate)} |"
        )
    sj = report.strict_json_validity
    lines.extend(
        [
            f"| **Strict JSON (`json` + `json_array`)** | {sj.total} | {sj.valid} | "
            f"{sj.invalid} | {_fmt_pct(sj.pass_rate)} |",
            "",
            f"- JSON repaired count: `{report.json_repaired_count}`",
            "",
            "## Question Type & Stage 2 Execution",
            "",
            "| Question Type | Total | Completed | Failed | Completion Rate |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for qt_name, qt_stats in report.by_question_type.items():
        lines.append(
            f"| `{qt_name}` | {qt_stats.total} | {qt_stats.completed} | {qt_stats.failed} | "
            f"{_fmt_pct(qt_stats.completion_rate)} |"
        )
    lines.extend(
        [
            "",
            f"- `fallback_no_python`: {report.fallback_no_python_count}/"
            f"{report.thinking_question_count} thinking questions "
            f"({_fmt_pct(report.fallback_no_python_rate)}), "
            f"{_fmt_pct(report.fallback_no_python_overall_rate)} overall",
            f"- `vision_verified` count: {report.vision_verified_count}",
            f"- Solver paths: `{report.solver_path_counts}`",
            "",
            "## Phase 2 / Phase 3 Quality Slots",
            "",
            "| Check | Status | Details | Rate |",
            "| --- | --- | --- | ---: |",
        ]
    )
    lr = report.local_rerecognition
    if lr.enabled:
        if lr.corrected_count is not None:
            details = (
                f"{lr.triggered_count}/{lr.evaluated_count} triggered, "
                f"{lr.corrected_count}/{lr.triggered_count} corrected "
                f"({_fmt_pct(lr.correction_rate)})"
            )
        else:
            details = f"{lr.triggered_count}/{lr.evaluated_count} triggered"
        lines.append(
            f"| Local Re-recognition | enabled | {details} | {_fmt_pct(lr.trigger_rate)} |"
        )
    else:
        lines.append("| Local Re-recognition | Not enabled (Phase 2 slot) | - | N/A |")

    sc = report.subtotal_check
    if sc.enabled:
        if sc.initial_passed_count is not None:
            lines.append(
                f"| Row/Col Subtotal Check (initial) | enabled | "
                f"{sc.initial_passed_count}/{sc.checked_count} passed | "
                f"{_fmt_pct(sc.initial_pass_rate)} |"
            )
            lines.append(f"| Subtotal Repairs | enabled | {sc.repaired_count} tables | - |")
        lines.append(
            f"| Row/Col Subtotal Check | enabled | {sc.passed_count}/{sc.checked_count} passed | "
            f"{_fmt_pct(sc.pass_rate)} |"
        )
    else:
        lines.append("| Row/Col Subtotal Check | Not enabled (Phase 3 slot) | - | N/A |")

    lines.extend(
        [
            "",
            f"## Dirty-Row `question_type` Normalization Warnings "
            f"({report.normalization_warning_count})",
            "",
        ]
    )
    if report.normalization_warnings:
        lines.extend(
            [
                "| Question ID | Raw Value | Normalized Type | Reason |",
                "| --- | --- | --- | --- |",
            ]
        )
        for w in report.normalization_warnings:
            lines.append(
                f"| `{w.question_id}` | {_md_escape(w.raw_question_type)} | "
                f"`{w.normalized_question_type.value}` | {_md_escape(w.reason)} |"
            )
    else:
        lines.append("None.")

    routing = report.confidence_routing
    lines.extend([
        "", "## Confidence Routing", "",
        "| Primary confidence | Questions |", "| --- | ---: |",
    ])
    for level, count in routing.by_level.items():
        lines.append(f"| {level.value} | {count} |")
    lines.extend([
        "",
        f"- Verification trigger rate (sampled/graded): {routing.triggered_count}/"
        f"{routing.graded_count} ({_fmt_pct(routing.trigger_rate)})",
        f"- Vote self-consistency (strict majority/sampled): {routing.consensus_count}/"
        f"{routing.triggered_count} ({_fmt_pct(routing.self_consistency_rate)})",
    ])

    tu = report.token_usage
    lines.extend(
        [
            "",
            "## Token Usage & Estimated Cost by Model Role",
            "",
            "| Model Role | Model IDs | Calls (OK/Err) | Prompt Tokens | "
            "Completion Tokens | Total Tokens | Cost (CNY) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for role_name, usage in tu.by_model_role.items():
        models_str = ", ".join(usage.model_ids) if usage.model_ids else "-"
        lines.append(
            f"| `{role_name}` | `{models_str}` | "
            f"{usage.calls} ({usage.ok_calls}/{usage.error_calls}) | "
            f"{usage.prompt_tokens} | {usage.completion_tokens} | {usage.total_tokens} | "
            f"{usage.estimated_cost_cny:.6f} |"
        )
    if tu.unlogged_calls or tu.unlogged_cost_cny:
        lines.append(
            f"| Historical usage without ledger entries | - | {tu.unlogged_calls} (—/—) | "
            f"— | — | — | {tu.unlogged_cost_cny:.6f} |"
        )
    lines.append(
        f"| **Total** | - | {tu.total_calls} ({tu.ok_calls}/{tu.error_calls}) | "
        f"{tu.prompt_tokens} | {tu.completion_tokens} | {tu.total_tokens} | "
        f"{tu.estimated_cost_cny:.6f} |"
    )

    lines.extend(["", f"## Failed Questions ({report.failed_count})", ""])
    if report.failed_questions:
        lines.extend(
            [
                "| Question ID | DocumentKey | Question Type | Format | "
                "Error | Validation Errors |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in report.failed_questions:
            val_err = "; ".join(item.validation_errors) if item.validation_errors else "-"
            lines.append(
                f"| `{item.question_id}` | `{item.document_key}` | `{item.question_type.value}` | "
                f"`{item.answer_format.value}` | {_md_escape(item.error)} | {_md_escape(val_err)} |"
            )
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def write_health_reports(
    store: RunStore,
    *,
    json_path: Path | None = None,
    md_path: Path | None = None,
) -> HealthReportPaths:
    """Build and atomically persist JSON and Markdown Health Reports for a Run."""
    report = build_health_report(store)
    target_json = json_path or store.health_report_json_path
    target_md = md_path or store.health_report_md_path
    atomic_write_text(target_json, report.model_dump_json(indent=2))
    atomic_write_text(target_md, render_health_report_markdown(report))
    return HealthReportPaths(json_path=target_json, md_path=target_md, report=report)


class AnswerChangeKind(StrEnum):
    """Per-Question comparison outcome between Run A and Run B."""

    UNCHANGED = "unchanged"
    ANSWER_CHANGED = "answer_changed"
    FIXED = "fixed"
    REGRESSED = "regressed"
    STILL_FAILED = "still_failed"
    ADDED_IN_B = "added_in_b"
    REMOVED_IN_B = "removed_in_b"


class MetricDelta(BaseModel):
    """Float/optional metric comparison between Run A and Run B."""

    model_config = ConfigDict(frozen=True)

    run_a: float | None = None
    run_b: float | None = None
    delta: float | None = None


class IntMetricDelta(BaseModel):
    """Integer metric comparison between Run A and Run B."""

    model_config = ConfigDict(frozen=True)

    run_a: int = 0
    run_b: int = 0
    delta: int = 0


class RoleUsageDelta(BaseModel):
    """Token and cost delta for a single Model Role."""

    model_config = ConfigDict(frozen=True)

    model_role: str
    calls: IntMetricDelta
    total_tokens: IntMetricDelta
    estimated_cost_cny: MetricDelta


class DiffGroupSummary(BaseModel):
    """Aggregated per-Question diff counts for a category or DocumentKey."""

    model_config = ConfigDict(frozen=True)

    total: int = 0
    unchanged: int = 0
    changed: int = 0
    answer_changed: int = 0
    fixed: int = 0
    regressed: int = 0
    still_failed: int = 0
    added_in_b: int = 0
    removed_in_b: int = 0


class QuestionAnswerDiff(BaseModel):
    """Single Question answer difference between Run A and Run B."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    document_key: str
    question_type: QuestionType
    answer_format: AnswerFormat
    change_kind: AnswerChangeKind
    status_a: str | None = None
    status_b: str | None = None
    answer_a: str | None = None
    answer_b: str | None = None


class RunComparison(BaseModel):
    """Cross-Run Health Report delta and per-Question answer diff summary."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    run_a_id: str
    run_b_id: str
    run_a_status: str
    run_b_status: str
    total_questions: IntMetricDelta
    completed_count: IntMetricDelta
    failed_count: IntMetricDelta
    pending_count: IntMetricDelta
    completion_rate: MetricDelta
    normalization_warning_count: IntMetricDelta
    fallback_no_python_count: IntMetricDelta
    fallback_no_python_rate: MetricDelta
    strict_json_pass_rate: MetricDelta
    format_pass_rates: dict[str, MetricDelta]
    local_rerecognition_trigger_rate: MetricDelta
    local_rerecognition_correction_rate: MetricDelta = Field(default_factory=MetricDelta)
    confidence_counts: dict[ConfidenceLevel, IntMetricDelta] = Field(default_factory=dict)
    verification_trigger_rate: MetricDelta = Field(default_factory=MetricDelta)
    vote_self_consistency_rate: MetricDelta = Field(default_factory=MetricDelta)
    subtotal_check_pass_rate: MetricDelta
    total_calls: IntMetricDelta
    total_tokens: IntMetricDelta
    estimated_cost_cny: MetricDelta
    by_model_role: dict[str, RoleUsageDelta]
    summary: DiffGroupSummary
    by_question_type: dict[str, DiffGroupSummary]
    by_answer_format: dict[str, DiffGroupSummary]
    by_document_key: dict[str, DiffGroupSummary]
    diffs: list[QuestionAnswerDiff]


def resolve_run_store(work_dir: Path, run_ref: str) -> RunStore:
    """Resolve a Run ID (under work_dir/runs) or direct Run directory path to a RunStore."""
    candidate_dir = Path(run_ref)
    if candidate_dir.is_dir():
        direct_store = RunStore(candidate_dir)
        if direct_store.exists():
            return direct_store
    return RunStore(work_dir / "runs" / run_ref)


def _int_delta(run_a: int, run_b: int) -> IntMetricDelta:
    return IntMetricDelta(run_a=run_a, run_b=run_b, delta=run_b - run_a)


def _float_delta(run_a: float | None, run_b: float | None) -> MetricDelta:
    delta = round(run_b - run_a, 8) if run_a is not None and run_b is not None else None
    return MetricDelta(run_a=run_a, run_b=run_b, delta=delta)


def _classify_question_diff(
    res_a: QuestionResult | None,
    res_b: QuestionResult | None,
) -> AnswerChangeKind:
    if res_a is None:
        return AnswerChangeKind.ADDED_IN_B
    if res_b is None:
        return AnswerChangeKind.REMOVED_IN_B

    valid_a = _is_strictly_valid(res_a, _strict_validation_errors(res_a))
    valid_b = _is_strictly_valid(res_b, _strict_validation_errors(res_b))

    if valid_a and valid_b:
        if res_a.answer == res_b.answer:
            return AnswerChangeKind.UNCHANGED
        return AnswerChangeKind.ANSWER_CHANGED
    if not valid_a and valid_b:
        return AnswerChangeKind.FIXED
    if valid_a and not valid_b:
        return AnswerChangeKind.REGRESSED
    return AnswerChangeKind.STILL_FAILED


def _is_material_diff(kind: AnswerChangeKind) -> bool:
    return kind not in (AnswerChangeKind.UNCHANGED, AnswerChangeKind.STILL_FAILED)


@dataclass
class _DiffAccumulator:
    total: int = 0
    unchanged: int = 0
    changed: int = 0
    answer_changed: int = 0
    fixed: int = 0
    regressed: int = 0
    still_failed: int = 0
    added_in_b: int = 0
    removed_in_b: int = 0

    def record(self, kind: AnswerChangeKind) -> None:
        self.total += 1
        setattr(self, kind.value, getattr(self, kind.value) + 1)
        if _is_material_diff(kind):
            self.changed += 1

    def to_summary(self) -> DiffGroupSummary:
        return DiffGroupSummary(
            total=self.total,
            unchanged=self.unchanged,
            changed=self.changed,
            answer_changed=self.answer_changed,
            fixed=self.fixed,
            regressed=self.regressed,
            still_failed=self.still_failed,
            added_in_b=self.added_in_b,
            removed_in_b=self.removed_in_b,
        )


def compare_runs(store_a: RunStore, store_b: RunStore) -> RunComparison:
    """Compare two Runs across health metrics, Model Role spend, and per-Question answers."""
    report_a = build_health_report(store_a)
    report_b = build_health_report(store_b)
    results_a = store_a.load_results()
    results_b = store_b.load_results()

    format_pass_rates = {
        fmt.value: _float_delta(
            report_a.format_validity[fmt.value].pass_rate,
            report_b.format_validity[fmt.value].pass_rate,
        )
        for fmt in AnswerFormat
    }

    role_keys = list(
        dict.fromkeys(
            [*report_a.token_usage.by_model_role.keys(), *report_b.token_usage.by_model_role.keys()]
        )
    )
    by_model_role: dict[str, RoleUsageDelta] = {}
    for role_name in role_keys:
        usage_a = report_a.token_usage.by_model_role.get(
            role_name, ModelRoleUsage(model_role=role_name)
        )
        usage_b = report_b.token_usage.by_model_role.get(
            role_name, ModelRoleUsage(model_role=role_name)
        )
        by_model_role[role_name] = RoleUsageDelta(
            model_role=role_name,
            calls=_int_delta(usage_a.calls, usage_b.calls),
            total_tokens=_int_delta(usage_a.total_tokens, usage_b.total_tokens),
            estimated_cost_cny=_float_delta(
                usage_a.estimated_cost_cny, usage_b.estimated_cost_cny
            ),
        )

    global_acc = _DiffAccumulator()
    qtype_accs: dict[str, _DiffAccumulator] = {qt.value: _DiffAccumulator() for qt in QuestionType}
    fmt_accs: dict[str, _DiffAccumulator] = {fmt.value: _DiffAccumulator() for fmt in AnswerFormat}
    doc_accs: dict[str, _DiffAccumulator] = {}
    diffs: list[QuestionAnswerDiff] = []

    for qid in sorted(set(results_a) | set(results_b)):
        res_a = results_a.get(qid)
        res_b = results_b.get(qid)
        ref = res_b if res_b is not None else res_a
        assert ref is not None

        kind = _classify_question_diff(res_a, res_b)
        global_acc.record(kind)
        qtype_accs[ref.question_type.value].record(kind)
        fmt_accs[ref.answer_format.value].record(kind)
        doc_accs.setdefault(ref.document_key, _DiffAccumulator()).record(kind)

        if _is_material_diff(kind):
            diffs.append(
                QuestionAnswerDiff(
                    question_id=qid,
                    document_key=ref.document_key,
                    question_type=ref.question_type,
                    answer_format=ref.answer_format,
                    change_kind=kind,
                    status_a=res_a.status if res_a else None,
                    status_b=res_b.status if res_b else None,
                    answer_a=res_a.answer if res_a else None,
                    answer_b=res_b.answer if res_b else None,
                )
            )

    return RunComparison(
        run_a_id=report_a.run_id,
        run_b_id=report_b.run_id,
        run_a_status=report_a.status,
        run_b_status=report_b.status,
        total_questions=_int_delta(report_a.total_questions, report_b.total_questions),
        completed_count=_int_delta(report_a.completed_count, report_b.completed_count),
        failed_count=_int_delta(report_a.failed_count, report_b.failed_count),
        pending_count=_int_delta(report_a.pending_count, report_b.pending_count),
        completion_rate=_float_delta(report_a.completion_rate, report_b.completion_rate),
        normalization_warning_count=_int_delta(
            report_a.normalization_warning_count, report_b.normalization_warning_count
        ),
        fallback_no_python_count=_int_delta(
            report_a.fallback_no_python_count, report_b.fallback_no_python_count
        ),
        fallback_no_python_rate=_float_delta(
            report_a.fallback_no_python_rate, report_b.fallback_no_python_rate
        ),
        strict_json_pass_rate=_float_delta(
            report_a.strict_json_validity.pass_rate, report_b.strict_json_validity.pass_rate
        ),
        format_pass_rates=format_pass_rates,
        local_rerecognition_trigger_rate=_float_delta(
            report_a.local_rerecognition.trigger_rate,
            report_b.local_rerecognition.trigger_rate,
        ),
        local_rerecognition_correction_rate=_float_delta(
            report_a.local_rerecognition.correction_rate,
            report_b.local_rerecognition.correction_rate,
        ),
        confidence_counts={
            level: _int_delta(
                report_a.confidence_routing.by_level[level],
                report_b.confidence_routing.by_level[level],
            )
            for level in ConfidenceLevel
        },
        verification_trigger_rate=_float_delta(
            report_a.confidence_routing.trigger_rate, report_b.confidence_routing.trigger_rate,
        ),
        vote_self_consistency_rate=_float_delta(
            report_a.confidence_routing.self_consistency_rate,
            report_b.confidence_routing.self_consistency_rate,
        ),
        subtotal_check_pass_rate=_float_delta(
            report_a.subtotal_check.pass_rate,
            report_b.subtotal_check.pass_rate,
        ),
        total_calls=_int_delta(
            report_a.token_usage.total_calls, report_b.token_usage.total_calls
        ),
        total_tokens=_int_delta(
            report_a.token_usage.total_tokens, report_b.token_usage.total_tokens
        ),
        estimated_cost_cny=_float_delta(
            report_a.token_usage.estimated_cost_cny, report_b.token_usage.estimated_cost_cny
        ),
        by_model_role=by_model_role,
        summary=global_acc.to_summary(),
        by_question_type={k: acc.to_summary() for k, acc in qtype_accs.items()},
        by_answer_format={k: acc.to_summary() for k, acc in fmt_accs.items()},
        by_document_key={k: doc_accs[k].to_summary() for k in sorted(doc_accs)},
        diffs=diffs,
    )


def _fmt_signed_int(val: int) -> str:
    return f"{val:+d}" if val != 0 else "0"


def _fmt_signed_pct(delta: float | None) -> str:
    if delta is None:
        return "N/A"
    return f"{delta * 100:+.2f}%"


def _render_diff_group_table(
    title: str,
    label_header: str,
    groups: Mapping[str, DiffGroupSummary],
) -> list[str]:
    lines = [
        f"### {title}",
        "",
        f"| {label_header} | Total | Unchanged | Changed | Answer Changed | "
        "Fixed | Regressed | Still Failed | Added | Removed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, grp in groups.items():
        lines.append(
            f"| `{key}` | {grp.total} | {grp.unchanged} | {grp.changed} | "
            f"{grp.answer_changed} | {grp.fixed} | {grp.regressed} | "
            f"{grp.still_failed} | {grp.added_in_b} | {grp.removed_in_b} |"
        )
    lines.append("")
    return lines


def render_comparison_markdown(comparison: RunComparison) -> str:
    """Render a RunComparison into human-readable GitHub-flavored Markdown."""
    lines: list[str] = [
        f"# Run Comparison: `{comparison.run_a_id}` vs `{comparison.run_b_id}`",
        "",
        f"- Run A: `{comparison.run_a_id}` (status: `{comparison.run_a_status}`)",
        f"- Run B: `{comparison.run_b_id}` (status: `{comparison.run_b_status}`)",
        "",
        "## Health Metric Deltas",
        "",
        "| Metric | Run A | Run B | Delta (B - A) |",
        "| --- | ---: | ---: | ---: |",
        f"| Total Questions | {comparison.total_questions.run_a} | "
        f"{comparison.total_questions.run_b} | "
        f"{_fmt_signed_int(comparison.total_questions.delta)} |",
        f"| Completed (Strict Valid) | {comparison.completed_count.run_a} | "
        f"{comparison.completed_count.run_b} | "
        f"{_fmt_signed_int(comparison.completed_count.delta)} |",
        f"| Failed / Invalid | {comparison.failed_count.run_a} | "
        f"{comparison.failed_count.run_b} | "
        f"{_fmt_signed_int(comparison.failed_count.delta)} |",
        f"| Pending | {comparison.pending_count.run_a} | "
        f"{comparison.pending_count.run_b} | "
        f"{_fmt_signed_int(comparison.pending_count.delta)} |",
        f"| Completion Rate | {_fmt_pct(comparison.completion_rate.run_a)} | "
        f"{_fmt_pct(comparison.completion_rate.run_b)} | "
        f"{_fmt_signed_pct(comparison.completion_rate.delta)} |",
        f"| Strict JSON Pass Rate | {_fmt_pct(comparison.strict_json_pass_rate.run_a)} | "
        f"{_fmt_pct(comparison.strict_json_pass_rate.run_b)} | "
        f"{_fmt_signed_pct(comparison.strict_json_pass_rate.delta)} |",
    ]
    for level, counts in comparison.confidence_counts.items():
        lines.append(f"| {level.value.title()} Confidence | {counts.run_a} | {counts.run_b} | "
                     f"{_fmt_signed_int(counts.delta)} |")
    for label, rate in [
        ("Verification Trigger Rate", comparison.verification_trigger_rate),
        ("Vote Self-consistency Rate", comparison.vote_self_consistency_rate),
    ]:
        lines.append(f"| {label} | {_fmt_pct(rate.run_a)} | {_fmt_pct(rate.run_b)} | "
                     f"{_fmt_signed_pct(rate.delta)} |")
    for fmt_name, fmt_delta in comparison.format_pass_rates.items():
        lines.append(
            f"| Format Pass Rate (`{fmt_name}`) | {_fmt_pct(fmt_delta.run_a)} | "
            f"{_fmt_pct(fmt_delta.run_b)} | {_fmt_signed_pct(fmt_delta.delta)} |"
        )
    lines.extend(
        [
            f"| Dirty-Row Warnings | {comparison.normalization_warning_count.run_a} | "
            f"{comparison.normalization_warning_count.run_b} | "
            f"{_fmt_signed_int(comparison.normalization_warning_count.delta)} |",
            f"| `fallback_no_python` Count | {comparison.fallback_no_python_count.run_a} | "
            f"{comparison.fallback_no_python_count.run_b} | "
            f"{_fmt_signed_int(comparison.fallback_no_python_count.delta)} |",
            f"| `fallback_no_python` Rate | {_fmt_pct(comparison.fallback_no_python_rate.run_a)} | "
            f"{_fmt_pct(comparison.fallback_no_python_rate.run_b)} | "
            f"{_fmt_signed_pct(comparison.fallback_no_python_rate.delta)} |",
            f"| Local Re-recognition Rate | "
            f"{_fmt_pct(comparison.local_rerecognition_trigger_rate.run_a)} | "
            f"{_fmt_pct(comparison.local_rerecognition_trigger_rate.run_b)} | "
            f"{_fmt_signed_pct(comparison.local_rerecognition_trigger_rate.delta)} |",
            f"| Local Re-recognition Correction Rate | "
            f"{_fmt_pct(comparison.local_rerecognition_correction_rate.run_a)} | "
            f"{_fmt_pct(comparison.local_rerecognition_correction_rate.run_b)} | "
            f"{_fmt_signed_pct(comparison.local_rerecognition_correction_rate.delta)} |",
            f"| Subtotal Check Pass Rate | "
            f"{_fmt_pct(comparison.subtotal_check_pass_rate.run_a)} | "
            f"{_fmt_pct(comparison.subtotal_check_pass_rate.run_b)} | "
            f"{_fmt_signed_pct(comparison.subtotal_check_pass_rate.delta)} |",
            f"| Total Calls | {comparison.total_calls.run_a} | "
            f"{comparison.total_calls.run_b} | "
            f"{_fmt_signed_int(comparison.total_calls.delta)} |",
            f"| Total Tokens | {comparison.total_tokens.run_a} | "
            f"{comparison.total_tokens.run_b} | "
            f"{_fmt_signed_int(comparison.total_tokens.delta)} |",
            f"| Estimated Cost (CNY) | "
            f"{comparison.estimated_cost_cny.run_a or 0.0:.6f} | "
            f"{comparison.estimated_cost_cny.run_b or 0.0:.6f} | "
            f"{comparison.estimated_cost_cny.delta or 0.0:+.6f} |",
            "",
            "## Token & Cost Deltas by Model Role",
            "",
            "| Model Role | Calls (A -> B / Delta) | Tokens (A -> B / Delta) | "
            "Cost CNY (A -> B / Delta) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for role_name, role_delta in comparison.by_model_role.items():
        cost_a = role_delta.estimated_cost_cny.run_a or 0.0
        cost_b = role_delta.estimated_cost_cny.run_b or 0.0
        cost_d = role_delta.estimated_cost_cny.delta or 0.0
        lines.append(
            f"| `{role_name}` | {role_delta.calls.run_a} -> {role_delta.calls.run_b} "
            f"({_fmt_signed_int(role_delta.calls.delta)}) | "
            f"{role_delta.total_tokens.run_a} -> {role_delta.total_tokens.run_b} "
            f"({_fmt_signed_int(role_delta.total_tokens.delta)}) | "
            f"{cost_a:.6f} -> {cost_b:.6f} ({cost_d:+.6f}) |"
        )

    lines.extend(["", "## Per-Question Answer Diff Summary", ""])
    lines.extend(_render_diff_group_table("Overall", "Scope", {"all": comparison.summary}))
    lines.extend(
        _render_diff_group_table(
            "By Question Type", "Question Type", comparison.by_question_type
        )
    )
    lines.extend(
        _render_diff_group_table(
            "By Answer Format", "Answer Format", comparison.by_answer_format
        )
    )
    lines.extend(
        _render_diff_group_table(
            "By Anonymous DocumentKey", "DocumentKey", comparison.by_document_key
        )
    )

    lines.extend([f"## Per-Question Answer Changes ({len(comparison.diffs)})", ""])
    if comparison.diffs:
        lines.extend(
            [
                "| Question ID | DocumentKey | Question Type | Format | Change | "
                "Answer A | Answer B |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for diff in comparison.diffs:
            lines.append(
                f"| `{diff.question_id}` | `{diff.document_key}` | "
                f"`{diff.question_type.value}` | `{diff.answer_format.value}` | "
                f"`{diff.change_kind.value}` | {_md_escape(diff.answer_a)} | "
                f"{_md_escape(diff.answer_b)} |"
            )
    else:
        lines.append("No per-question answer changes detected.")
    lines.append("")
    return "\n".join(lines)
