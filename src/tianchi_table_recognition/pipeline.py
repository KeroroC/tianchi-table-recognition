"""End-to-end Run orchestration for Stage 1 caching, Stage 2 solving, and Submission export."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from tianchi_table_recognition.confidence import verification_roles
from tianchi_table_recognition.config import AppConfig
from tianchi_table_recognition.dataset import (
    load_dataset,
    load_question_ids,
    load_submission_template,
)
from tianchi_table_recognition.gateway import (
    BudgetExceededError,
    BudgetReason,
    ComplianceError,
    ModelGateway,
    ModelTransport,
)
from tianchi_table_recognition.image_quality import ImageEnhancementConfig
from tianchi_table_recognition.layout import LayoutAnalysisConfig
from tianchi_table_recognition.models import (
    ConfidenceDecision,
    ConfidenceLevel,
    Question,
    QuestionResult,
    QuestionType,
    RunStage,
    RunStatus,
    SourceDocumentRef,
    VerificationMode,
)
from tianchi_table_recognition.preprocessing import OriginalPageStore
from tianchi_table_recognition.reporting import (
    HealthReportPaths,
    RunComparison,
    compare_runs,
    resolve_run_store,
    summarize_local_rerecognition,
    write_health_reports,
)
from tianchi_table_recognition.rerecognition import LocalRerecognizer
from tianchi_table_recognition.run_store import (
    RunResumeError,
    RunStore,
    RunUsage,
    is_question_completed,
)
from tianchi_table_recognition.stage1 import (
    DocumentExtractionResult,
    PageArtifactCache,
    Stage1PreprocessingOptions,
    extract_document,
)
from tianchi_table_recognition.stage2 import Stage2Router
from tianchi_table_recognition.submission import SubmissionExportResult, export_submission
from tianchi_table_recognition.validator import AnswerValidator

logger = logging.getLogger(__name__)


class RunSummary(BaseModel):
    """Summary returned after executing a pipeline Run."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    run_dir: Path
    status: RunStatus = RunStatus.COMPLETED
    stage: RunStage = RunStage.ALL
    total_questions: int
    succeeded_count: int
    failed_count: int
    cached_document_count: int = 0
    skipped_count: int = 0
    pending_count: int = 0
    warnings_count: int
    calls_used: int = 0
    cost_cny_used: float = 0.0
    budget_exceeded_reason: BudgetReason | None = None
    submission_result: SubmissionExportResult | None = None
    health_report_json_path: Path | None = None
    health_report_md_path: Path | None = None


def _export_run_submission(
    config: AppConfig,
    *,
    run_id: str,
    template_ids: Sequence[str],
    results_by_id: dict[str, QuestionResult],
    allow_partial: bool,
    output_path: Path | None,
) -> SubmissionExportResult:
    target_out = output_path or (config.work_dir / "submissions" / f"{run_id}.xlsx")
    return export_submission(
        template_ids,
        results_by_id,
        target_out,
        allow_partial=allow_partial,
    )


def _generate_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{stamp}_{uuid.uuid4().hex[:6]}"


def _drain_pending_futures[ItemT, ResultT](
    pending: dict[Future[ResultT], ItemT],
    *,
    on_result: Callable[[ItemT, ResultT], None],
    on_error: Callable[[ItemT, Exception], None],
) -> tuple[ComplianceError | None, BudgetExceededError | None]:
    """Cancel unstarted futures, wait for running ones, and drain finished results."""
    for fut in list(pending):
        fut.cancel()
    if pending:
        wait(pending)

    compliance_err: ComplianceError | None = None
    budget_err: BudgetExceededError | None = None
    for fut, item in list(pending.items()):
        if fut.cancelled():
            continue
        try:
            res = fut.result()
        except ComplianceError as exc:
            if compliance_err is None:
                compliance_err = exc
        except BudgetExceededError as exc:
            if budget_err is None:
                budget_err = exc
        except Exception as exc:
            on_error(item, exc)
        else:
            on_result(item, res)
    pending.clear()
    return compliance_err, budget_err


def _run_bounded[ItemT, ResultT](
    items: Sequence[ItemT],
    worker: Callable[[ItemT], ResultT],
    *,
    max_concurrency: int,
    stop_predicate: Callable[[], bool],
    on_result: Callable[[ItemT, ResultT], None],
    on_error: Callable[[ItemT, Exception], None],
) -> tuple[BudgetExceededError | None, bool]:
    """Execute items with bounded concurrency, halting new submissions on budget/interrupt."""
    budget_error: BudgetExceededError | None = None
    interrupted = False

    if max_concurrency <= 1:
        for item in items:
            if stop_predicate():
                break
            try:
                res = worker(item)
            except KeyboardInterrupt:
                interrupted = True
                break
            except ComplianceError:
                raise
            except BudgetExceededError as exc:
                budget_error = exc
                break
            except Exception as exc:
                on_error(item, exc)
            else:
                on_result(item, res)
        return budget_error, interrupted

    item_iter = iter(items)
    pending: dict[Future[ResultT], ItemT] = {}
    compliance_err: ComplianceError | None = None

    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:

        def _submit_next() -> bool:
            if stop_predicate() or budget_error is not None or interrupted or compliance_err:
                return False
            try:
                nxt = next(item_iter)
            except StopIteration:
                return False
            pending[pool.submit(worker, nxt)] = nxt
            return True

        while len(pending) < max_concurrency and _submit_next():
            pass

        while pending:
            try:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                interrupted = True
                drain_comp, drain_budget = _drain_pending_futures(
                    pending, on_result=on_result, on_error=on_error
                )
                if drain_comp is not None:
                    raise drain_comp from None
                if budget_error is None:
                    budget_error = drain_budget
                break

            for fut in done:
                item = pending.pop(fut)
                try:
                    res = fut.result()
                except ComplianceError as exc:
                    if compliance_err is None:
                        compliance_err = exc
                except BudgetExceededError as exc:
                    if budget_error is None:
                        budget_error = exc
                except Exception as exc:
                    on_error(item, exc)
                else:
                    on_result(item, res)

            if compliance_err is not None:
                _drain_pending_futures(pending, on_result=on_result, on_error=on_error)
                raise compliance_err

            if not (stop_predicate() or budget_error is not None or interrupted):
                while len(pending) < max_concurrency and _submit_next():
                    pass

    return budget_error, interrupted


def _build_summary(
    *,
    run_id: str,
    run_dir: Path,
    status: RunStatus,
    stage: RunStage,
    total_questions: int,
    succeeded_count: int,
    failed_count: int,
    skipped_count: int,
    pending_count: int,
    warnings_count: int,
    gateway: ModelGateway,
    budget_error: BudgetExceededError | None,
    submission_result: SubmissionExportResult | None = None,
    report_paths: HealthReportPaths | None = None,
    cached_document_count: int,
) -> RunSummary:
    return RunSummary(
        run_id=run_id,
        run_dir=run_dir,
        status=status,
        stage=stage,
        total_questions=total_questions,
        succeeded_count=succeeded_count,
        failed_count=failed_count,
        cached_document_count=cached_document_count,
        skipped_count=skipped_count,
        pending_count=pending_count,
        warnings_count=warnings_count,
        calls_used=gateway.calls_used,
        cost_cny_used=gateway.cost_cny_used,
        budget_exceeded_reason=budget_error.reason if budget_error else None,
        submission_result=submission_result,
        health_report_json_path=report_paths.json_path if report_paths else None,
        health_report_md_path=report_paths.md_path if report_paths else None,
    )


@dataclass(frozen=True)
class _FinalizedRunState:
    succeeded_count: int
    failed_count: int
    pending_count: int
    report_paths: HealthReportPaths


def _finalize_run_state(
    *,
    store: RunStore,
    run_meta: dict[str, Any],
    results_by_id: dict[str, QuestionResult],
    questions: Sequence[Question],
    gateway: ModelGateway,
    status: RunStatus,
    budget_error: BudgetExceededError | None,
    local_rerecognition_enabled: bool = False,
) -> _FinalizedRunState:
    ordered_ids = [q.id for q in questions]
    store.flush_results(results_by_id, ordered_ids=ordered_ids)

    succeeded_count = sum(1 for q in questions if is_question_completed(results_by_id.get(q.id)))
    failed_count = sum(
        1
        for q in questions
        if (res := results_by_id.get(q.id)) is not None and res.status == "failed"
    )
    pending_ids = [q.id for q in questions if q.id not in results_by_id]

    solver_path_counts: dict[str, int] = {}
    fallback_no_python_ids: list[str] = []
    vision_verified_count = 0
    evaluated_results = list(results_by_id.values())
    for res in evaluated_results:
        if res.solver_path:
            solver_path_counts[res.solver_path] = solver_path_counts.get(res.solver_path, 0) + 1
        if res.fallback_no_python:
            fallback_no_python_ids.append(res.question_id)
        if res.vision_verified:
            vision_verified_count += 1

    run_meta["stage2_summary"] = {
        "solver_path_counts": solver_path_counts,
        "fallback_no_python_count": len(fallback_no_python_ids),
        "fallback_no_python_ids": fallback_no_python_ids,
        "vision_verified_count": vision_verified_count,
    }
    if local_rerecognition_enabled:
        run_meta["local_rerecognition"] = summarize_local_rerecognition(
            evaluated_results
        ).model_dump(mode="json")
    run_meta["status"] = status.value
    run_meta["updated_at"] = datetime.now(UTC).isoformat()
    run_meta["calls_used"] = gateway.calls_used
    run_meta["cost_cny_used"] = gateway.cost_cny_used
    run_meta["budget_exceeded_reason"] = budget_error.reason if budget_error else None
    run_meta["completed_question_count"] = sum(is_question_completed(r) for r in evaluated_results)
    run_meta["failed_question_count"] = sum(r.status == "failed" for r in evaluated_results)
    run_meta["pending_question_ids"] = [
        qid for qid in run_meta["pending_question_ids"] if qid not in results_by_id
    ]
    store.save_meta(run_meta)
    report_paths = write_health_reports(store)
    return _FinalizedRunState(
        succeeded_count=succeeded_count,
        failed_count=failed_count,
        pending_count=len(pending_ids),
        report_paths=report_paths,
    )


def run_pipeline(
    config: AppConfig,
    transport: ModelTransport,
    *,
    selected_ids: Sequence[str] | None = None,
    run_id: str | None = None,
    export: bool = True,
    allow_partial: bool = False,
    output_path: Path | None = None,
    stage: RunStage = RunStage.ALL,
    resume: bool = False,
) -> RunSummary:
    """Execute Stage 1 extraction/caching, Stage 2 solving, and Submission export."""
    if resume and not run_id:
        raise RunResumeError("--resume requires an explicit --run-id.")

    active_run_id = run_id or _generate_run_id()
    run_dir = config.work_dir / "runs" / active_run_id
    store = RunStore(run_dir)

    existing_meta: dict[str, Any] | None = None
    results_by_id: dict[str, QuestionResult] = {}
    prior_usage = RunUsage()
    if resume:
        if not store.exists():
            raise FileNotFoundError(f"Cannot resume missing Run directory: {run_dir}")
        existing_meta = store.load_meta()
        if selected_ids is None and existing_meta and existing_meta.get("selected_ids"):
            selected_ids = list(existing_meta["selected_ids"])
        results_by_id = store.load_results()
        prior_usage = store.load_usage(existing_meta or {}, store.load_ledger_entries())

    loaded = load_dataset(
        config.questions_path,
        config.documents_dir_path,
        selected_ids=selected_ids,
        checkpoint_ids=results_by_id.keys(),
    )

    template_ids = None
    if export and stage != RunStage.STAGE1:
        template_ids = load_submission_template(
            config.submission_template_path, expected_ids=loaded.all_question_ids
        )

    if stage != RunStage.STAGE1 and config.verification_mode == VerificationMode.CROSS_MODEL:
        for visual in {q.question_type == QuestionType.STRUCTURE for q in loaded.questions}:
            verification_roles(config.verification_mode, visual, config.model_for_role)
    if not resume:
        run_dir.mkdir(parents=True, exist_ok=True)
        store.reset_for_fresh_run()

    invalidated: dict[str, str] = {}
    for qid, res in results_by_id.items():
        if res.input_fingerprint is None:
            invalidated[qid] = "missing input fingerprint"
        elif res.input_fingerprint != loaded.input_fingerprints.get(qid):
            invalidated[qid] = "input changed or unavailable"
    if invalidated:
        store.invalidate_results(list(invalidated))
        for qid in invalidated:
            del results_by_id[qid]
        store.flush_results(results_by_id)
        logger.warning(
            "Resume discarded checkpoints with changed or unverifiable inputs (count=%d). "
            "See invalidated_checkpoints in run_meta.json for IDs and reasons.",
            len(invalidated),
        )

    if stage == RunStage.STAGE1:
        pending_questions = list(loaded.questions)
        skipped_count = 0
    else:
        pending_questions = [
            q for q in loaded.questions if not is_question_completed(results_by_id.get(q.id))
        ]
        skipped_count = len(loaded.questions) - len(pending_questions)

    # --ids limits this invocation. Keep the Run's full scope for reports and later resumes.
    run_selection = None
    if selected_ids and (existing_meta is None or existing_meta.get("selected_ids")):
        previous_selection = (existing_meta or {}).get("selected_ids") or []
        known_ids = set(selected_ids).union(previous_selection, results_by_id, invalidated)
        run_selection = sorted(known_ids & loaded.all_question_ids)
    run_scope = loaded.all_question_ids if run_selection is None else set(run_selection)
    run_meta: dict[str, Any] = {
        "run_id": active_run_id,
        "created_at": (
            existing_meta["created_at"]
            if existing_meta and "created_at" in existing_meta
            else datetime.now(UTC).isoformat()
        ),
        "updated_at": datetime.now(UTC).isoformat(),
        "status": RunStatus.RUNNING.value,
        "stage": stage.value,
        "selected_ids": run_selection,
        "question_count": len(run_scope),
        "pending_question_ids": sorted(run_scope - results_by_id.keys()),
        "completed_question_count": sum(is_question_completed(r) for r in results_by_id.values()),
        "failed_question_count": sum(r.status == "failed" for r in results_by_id.values()),
        "resumed_skipped_count": skipped_count,
        "invalidated_checkpoints": invalidated,
        "calls_used": prior_usage.calls_used,
        "cost_cny_used": prior_usage.cost_cny_used,
        "budget": {
            "max_concurrency": config.max_concurrency,
            "max_retries": config.max_retries,
            "max_calls": config.max_calls,
            "max_cost_cny": config.max_cost_cny,
        },
        "normalization_warnings": [w.model_dump(mode="json") for w in loaded.warnings],
        "document_registry": {
            key: {
                "document_hash": ref.document_hash,
                "file_name": ref.file_name,
                "media_type": ref.media_type,
            }
            for key, ref in loaded.documents.items()
        },
    }
    if prior_usage.unlogged_calls or prior_usage.unlogged_cost_cny:
        run_meta["usage_before_ledger"] = {
            "calls_used": prior_usage.unlogged_calls,
            "cost_cny_used": prior_usage.unlogged_cost_cny,
        }
    store.save_meta(run_meta)

    gateway = ModelGateway(
        config=config,
        transport=transport,
        run_id=active_run_id,
        ledger_path=store.ledger_path,
        initial_calls_used=prior_usage.calls_used,
        initial_cost_cny_used=prior_usage.cost_cny_used,
    )
    cache_dir = config.work_dir / "cache"
    cache = PageArtifactCache(cache_dir)
    page_store = OriginalPageStore(cache_dir)
    validator = AnswerValidator(gateway=gateway)
    rerecognizer = LocalRerecognizer(
        gateway=gateway,
        enabled=config.enable_local_rerecognition,
        max_attempts=config.local_rerecognition_max_attempts,
        margin_px=config.local_rerecognition_margin_px,
        max_cells_per_round=config.local_rerecognition_max_cells_per_round,
    )
    solver = Stage2Router(
        gateway=gateway, validator=validator, rerecognizer=rerecognizer,
        verification_mode=config.verification_mode, vote_fallback=config.vote_fallback,
    )
    preprocessing_options = Stage1PreprocessingOptions(
        enable_image_enhancement=config.enable_image_enhancement,
        enable_table_region_crop=config.enable_table_region_crop,
        enhancement=ImageEnhancementConfig(
            low_res_min_edge=config.low_res_min_edge,
            low_res_max_edge=config.low_res_max_edge,
            upscale_factor=config.low_res_upscale_factor,
            clahe_clip_limit=config.clahe_clip_limit,
            clahe_tile_grid_size=config.clahe_tile_grid_size,
        ),
        layout=LayoutAnalysisConfig(margin_px=config.table_region_margin_px),
    )
    run_meta["stage1_options"] = {
        "extraction_strategy": config.extraction_strategy,
        "enable_image_enhancement": preprocessing_options.enable_image_enhancement,
        "enable_table_region_crop": preprocessing_options.enable_table_region_crop,
        "preprocessing_hash": preprocessing_options.cache_fingerprint(),
    }
    run_meta["stage2_options"] = {
        "verification_mode": config.verification_mode,
        "vote_fallback": config.vote_fallback,
        "subtotal_check": stage != RunStage.STAGE1,
        "enable_local_rerecognition": config.enable_local_rerecognition,
        "local_rerecognition_max_attempts": config.local_rerecognition_max_attempts,
        "local_rerecognition_margin_px": config.local_rerecognition_margin_px,
        "local_rerecognition_max_cells_per_round": config.local_rerecognition_max_cells_per_round,
    }

    questions_by_doc: dict[str, list[Question]] = {}
    for question in loaded.questions:
        questions_by_doc.setdefault(question.document_key, []).append(question)

    if stage == RunStage.STAGE1:
        target_doc_keys = list(loaded.documents)
    else:
        pending_doc_keys = {q.document_key for q in pending_questions}
        target_doc_keys = [key for key in loaded.documents if key in pending_doc_keys]

    target_docs = [loaded.documents[key] for key in target_doc_keys]
    extractions_by_doc: dict[str, DocumentExtractionResult] = {}
    stage1_errors: dict[str, str] = {}

    def _extract_one(doc_ref: SourceDocumentRef) -> DocumentExtractionResult:
        return extract_document(
            doc_ref=doc_ref,
            gateway=gateway,
            cache=cache,
            questions=questions_by_doc.get(doc_ref.document_key, ()),
            page_store=page_store,
            pdf_render_dpi=config.pdf_render_dpi,
            pdf_triage_page_threshold=config.pdf_triage_page_threshold,
            pdf_triage_thumbnail_dpi=config.pdf_triage_thumbnail_dpi,
            cache_only=(stage == RunStage.STAGE2),
            preprocessing_options=preprocessing_options,
        )

    def _on_stage1_ok(doc_ref: SourceDocumentRef, res: DocumentExtractionResult) -> None:
        extractions_by_doc[doc_ref.document_key] = res

    def _on_stage1_err(doc_ref: SourceDocumentRef, exc: Exception) -> None:
        stage1_errors[doc_ref.document_key] = str(exc)

    budget_error, interrupted = _run_bounded(
        target_docs,
        _extract_one,
        max_concurrency=config.max_concurrency,
        stop_predicate=lambda: gateway.is_budget_exceeded,
        on_result=_on_stage1_ok,
        on_error=_on_stage1_err,
    )
    if budget_error is None:
        budget_error = gateway.budget_exceeded_error

    run_meta["stage1_summary"] = {
        key: {
            "page_count": res.page_count,
            "triage_mode": res.triage_mode,
            "extracted_pages": list(res.candidate_pages),
            "table_region_count": sum(len(a.table_regions) for a in res.artifacts),
            "preprocessing_operations": [
                list(a.preprocessing.operations_applied) if a.preprocessing else []
                for a in res.artifacts
            ],
        }
        for key, res in extractions_by_doc.items()
    }
    if stage1_errors:
        run_meta["stage1_errors"] = dict(stage1_errors)

    if interrupted or budget_error is not None:
        halt_status = RunStatus.INTERRUPTED if interrupted else RunStatus.BUDGET_EXCEEDED
        finalized = _finalize_run_state(
            store=store,
            run_meta=run_meta,
            results_by_id=results_by_id,
            questions=loaded.questions,
            gateway=gateway,
            status=halt_status,
            budget_error=budget_error,
            local_rerecognition_enabled=config.enable_local_rerecognition is True,
        )
        return _build_summary(
            run_id=active_run_id,
            run_dir=run_dir,
            status=halt_status,
            stage=stage,
            total_questions=len(loaded.questions),
            succeeded_count=finalized.succeeded_count,
            failed_count=finalized.failed_count,
            cached_document_count=len(extractions_by_doc),
            skipped_count=skipped_count,
            pending_count=finalized.pending_count,
            warnings_count=len(loaded.warnings),
            gateway=gateway,
            budget_error=budget_error,
            report_paths=finalized.report_paths,
        )

    if stage == RunStage.STAGE1:
        run_meta["status"] = RunStatus.STAGE1_COMPLETED.value
        run_meta["updated_at"] = datetime.now(UTC).isoformat()
        run_meta["calls_used"] = gateway.calls_used
        run_meta["cost_cny_used"] = gateway.cost_cny_used
        store.save_meta(run_meta)
        report_paths = write_health_reports(store)
        return _build_summary(
            run_id=active_run_id,
            run_dir=run_dir,
            status=RunStatus.STAGE1_COMPLETED,
            stage=stage,
            total_questions=len(loaded.questions),
            succeeded_count=0,
            failed_count=len(stage1_errors),
            cached_document_count=len(extractions_by_doc),
            skipped_count=0,
            pending_count=len(loaded.questions),
            warnings_count=len(loaded.warnings),
            gateway=gateway,
            budget_error=None,
            report_paths=report_paths,
        )

    def _record_result(question: Question, res: QuestionResult) -> None:
        fingerprint = loaded.input_fingerprints[question.id]
        result = res.model_copy(update={"input_fingerprint": fingerprint})
        store.record_result(result)
        results_by_id[question.id] = result

    def _record_failure(question: Question, reason: str, error: str) -> None:
        result = QuestionResult(
            question_id=question.id,
            document_key=question.document_key,
            question_type=question.question_type,
            answer_format=question.answer_format,
            status="failed",
            error=error,
            confidence=ConfidenceDecision(
                level=ConfidenceLevel.LOW, reasons=(reason,), mode=config.verification_mode
            ),
        )
        _record_result(question, result)

    stage2_candidates: list[Question] = []
    for question in pending_questions:
        if question.document_key not in extractions_by_doc:
            _record_failure(
                question=question,
                reason="missing_stage1_evidence",
                error=stage1_errors.get(question.document_key, "Stage 1 extraction missing"),
            )
        else:
            stage2_candidates.append(question)

    def _solve_one(question: Question) -> QuestionResult:
        extraction = extractions_by_doc[question.document_key]
        return solver.solve(
            question,
            extraction.artifacts,
            preserved_pages=extraction.preserved_pages,
        )

    def _on_stage2_err(question: Question, exc: Exception) -> None:
        _record_failure(question, "stage2_error", str(exc))

    budget_error, interrupted = _run_bounded(
        stage2_candidates,
        _solve_one,
        max_concurrency=config.max_concurrency,
        stop_predicate=lambda: gateway.is_budget_exceeded,
        on_result=_record_result,
        on_error=_on_stage2_err,
    )
    if budget_error is None:
        budget_error = gateway.budget_exceeded_error

    if interrupted:
        final_status = RunStatus.INTERRUPTED
    elif budget_error is not None:
        final_status = RunStatus.BUDGET_EXCEEDED
    else:
        final_status = RunStatus.COMPLETED

    finalized = _finalize_run_state(
        store=store,
        run_meta=run_meta,
        results_by_id=results_by_id,
        questions=loaded.questions,
        gateway=gateway,
        status=final_status,
        budget_error=budget_error,
        local_rerecognition_enabled=config.enable_local_rerecognition is True,
    )

    submission_result: SubmissionExportResult | None = None
    if template_ids is not None and final_status == RunStatus.COMPLETED:
        submission_result = _export_run_submission(
            config,
            run_id=active_run_id,
            template_ids=template_ids,
            results_by_id=results_by_id,
            allow_partial=allow_partial,
            output_path=output_path,
        )

    return _build_summary(
        run_id=active_run_id,
        run_dir=run_dir,
        status=final_status,
        stage=stage,
        total_questions=len(loaded.questions),
        succeeded_count=finalized.succeeded_count,
        failed_count=finalized.failed_count,
        cached_document_count=len(extractions_by_doc),
        skipped_count=skipped_count,
        pending_count=finalized.pending_count,
        warnings_count=len(loaded.warnings),
        gateway=gateway,
        budget_error=budget_error,
        submission_result=submission_result,
        report_paths=finalized.report_paths,
    )


def export_existing_run(
    config: AppConfig,
    *,
    run_id: str,
    allow_partial: bool = False,
    output_path: Path | None = None,
) -> SubmissionExportResult:
    """Export a Submission from a Run's consolidated results and subsequent checkpoints."""
    store = RunStore(config.work_dir / "runs" / run_id)
    if not store.results_path.is_file():
        raise FileNotFoundError(f"Run results not found: {store.results_path}")

    template_ids = load_submission_template(
        config.submission_template_path, expected_ids=load_question_ids(config.questions_path)
    )
    results_by_id = store.load_results()
    return _export_run_submission(
        config,
        run_id=run_id,
        template_ids=template_ids,
        results_by_id=results_by_id,
        allow_partial=allow_partial,
        output_path=output_path,
    )


def generate_run_health_report(
    config: AppConfig,
    *,
    run_id: str,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> HealthReportPaths:
    """Regenerate JSON and Markdown Health Reports for a persisted Run."""
    store = resolve_run_store(config.work_dir, run_id)
    return write_health_reports(store, json_path=output_json, md_path=output_md)


def compare_existing_runs(
    config: AppConfig,
    *,
    run_a: str,
    run_b: str,
) -> RunComparison:
    """Compare two persisted Runs by run ID or Run directory path."""
    store_a = resolve_run_store(config.work_dir, run_a)
    store_b = resolve_run_store(config.work_dir, run_b)
    return compare_runs(store_a, store_b)
