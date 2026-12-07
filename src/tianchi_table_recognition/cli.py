"""Command-line interface for the Tianchi 532510 table recognition pipeline."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from tianchi_table_recognition.config import CLIOverrides, load_config
from tianchi_table_recognition.dataset import DatasetSchemaError
from tianchi_table_recognition.gateway import (
    BailianOpenAITransport,
    ComplianceError,
    ModelTransport,
)
from tianchi_table_recognition.io_utils import atomic_write_text
from tianchi_table_recognition.models import (
    ExtractionStrategy,
    RunStage,
    RunStatus,
    VerificationMode,
    VoteFallback,
)
from tianchi_table_recognition.pipeline import (
    compare_existing_runs,
    export_existing_run,
    generate_run_health_report,
    run_pipeline,
)
from tianchi_table_recognition.reporting import render_comparison_markdown
from tianchi_table_recognition.run_store import RunResumeError
from tianchi_table_recognition.submission import SubmissionGateError

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_BUDGET_EXCEEDED = 3
EXIT_INTERRUPTED = 130


def _add_common_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--questions-file", type=Path, default=None)
    parser.add_argument("--template-file", type=Path, default=None)
    parser.add_argument("--documents-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser."""
    parser = argparse.ArgumentParser(
        prog="ttr",
        description="Tianchi 532510 multimodal table recognition and QA pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run Stage 1 extraction, Stage 2 QA, and export")
    _add_common_dataset_args(run_parser)
    run_parser.add_argument("--bailian-base-url", type=str, default=None)
    run_parser.add_argument("--vision-extract-model", type=str, default=None)
    run_parser.add_argument(
        "--extraction-strategy", choices=list(ExtractionStrategy),
        help="Use Qwen-VL alone (vlm) or DashScope OCR text with Qwen-VL structure (ocr_vlm)",
    )
    run_parser.add_argument("--text-reason-model", type=str, default=None)
    run_parser.add_argument("--pdf-render-dpi", type=int, default=None)
    run_parser.add_argument("--pdf-triage-page-threshold", type=int, default=None)
    run_parser.add_argument(
        "--image-enhancement",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Layer 1 quality-aware rotation, deskew, upscaling, and CLAHE/shadow removal",
    )
    run_parser.add_argument(
        "--table-region-crop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Layer 2 layout detection and TableRegion cropping before Stage 1 extraction",
    )
    run_parser.add_argument(
        "--local-rerecognition",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Default: reread subtotal mismatches. Enable to also reread low-confidence "
        "answers, or disable to skip all local visual rereads.",
    )
    run_parser.add_argument("--local-rerecognition-max-attempts", type=int, default=None)
    run_parser.add_argument(
        "--verification-mode", choices=list(VerificationMode),
        help="Verify medium/low confidence answers by repeated sampling or across Qwen models",
    )
    run_parser.add_argument(
        "--vote-fallback", choices=list(VoteFallback),
        help="Preferred valid ballot when there is no strict majority",
    )
    run_parser.add_argument("--max-concurrency", type=int, default=None)
    run_parser.add_argument("--max-retries", type=int, default=None)
    run_parser.add_argument("--retry-base-delay", type=float, default=None)
    run_parser.add_argument("--retry-max-delay", type=float, default=None)
    run_parser.add_argument("--max-cost-cny", type=float, default=None)
    run_parser.add_argument("--max-calls", type=int, default=None)
    run_parser.add_argument(
        "--stage",
        choices=[s.value for s in RunStage],
        default=RunStage.ALL.value,
        help="Pipeline stage to execute (all, stage1 cache build, or cache-only stage2)",
    )
    run_parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume --run-id, reusing successful answers whose question and source document "
            "still match. Legacy checkpoints without input fingerprints are recomputed."
        ),
    )
    run_parser.add_argument("--ids", type=str, default=None, help="Comma-separated question IDs")
    run_parser.add_argument("--run-id", type=str, default=None)
    run_parser.add_argument("--output", type=Path, default=None)
    run_parser.add_argument("--allow-partial", action="store_true")
    run_parser.add_argument("--no-export", action="store_true")

    export_parser = subparsers.add_parser("export", help="Export Submission from an existing Run")
    _add_common_dataset_args(export_parser)
    export_parser.add_argument("--run-id", type=str, required=True)
    export_parser.add_argument("--output", type=Path, default=None)
    export_parser.add_argument("--allow-partial", action="store_true")

    report_parser = subparsers.add_parser(
        "report", help="Generate or regenerate JSON and Markdown Health Reports for a Run"
    )
    report_parser.add_argument("run_ref", nargs="?", default=None, help="Run ID or directory path")
    report_parser.add_argument("--run-id", type=str, default=None, help="Run ID to inspect")
    report_parser.add_argument("--work-dir", type=Path, default=None)
    report_parser.add_argument("--output-json", type=Path, default=None)
    report_parser.add_argument("--output-md", type=Path, default=None)

    compare_parser = subparsers.add_parser(
        "compare", help="Compare Health Report metrics and Question answers across two Runs"
    )
    compare_parser.add_argument("run_a", type=str, help="Baseline Run ID or directory path")
    compare_parser.add_argument("run_b", type=str, help="Candidate Run ID or directory path")
    compare_parser.add_argument("--work-dir", type=Path, default=None)
    compare_parser.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Comparison output format",
    )
    compare_parser.add_argument("--output", type=Path, default=None)

    return parser


def _parse_ids(raw_ids: str | None) -> list[str] | None:
    if not raw_ids:
        return None
    parsed = [item.strip() for item in raw_ids.split(",") if item.strip()]
    return parsed or None


def _resolve_report_run_ref(run_ref: str | None, run_id_flag: str | None) -> str:
    if run_ref and run_id_flag and run_ref != run_id_flag:
        raise ValueError(
            f"Conflicting run references provided: positional {run_ref!r} "
            f"vs --run-id {run_id_flag!r}"
        )
    resolved = run_id_flag or run_ref
    if not resolved:
        raise ValueError("A Run ID or Run directory path is required (positional or --run-id).")
    return resolved


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: ModelTransport | None = None,
) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    overrides = CLIOverrides(
        dataset_dir=getattr(args, "dataset_dir", None),
        questions_file=getattr(args, "questions_file", None),
        submission_template_file=getattr(args, "template_file", None),
        documents_dir=getattr(args, "documents_dir", None),
        work_dir=getattr(args, "work_dir", None),
        bailian_base_url=getattr(args, "bailian_base_url", None),
        vision_extract_model=getattr(args, "vision_extract_model", None),
        extraction_strategy=getattr(args, "extraction_strategy", None),
        text_reason_model=getattr(args, "text_reason_model", None),
        pdf_render_dpi=getattr(args, "pdf_render_dpi", None),
        pdf_triage_page_threshold=getattr(args, "pdf_triage_page_threshold", None),
        max_concurrency=getattr(args, "max_concurrency", None),
        max_retries=getattr(args, "max_retries", None),
        retry_base_delay_seconds=getattr(args, "retry_base_delay", None),
        retry_max_delay_seconds=getattr(args, "retry_max_delay", None),
        max_cost_cny=getattr(args, "max_cost_cny", None),
        max_calls=getattr(args, "max_calls", None),
        vote_fallback=getattr(args, "vote_fallback", None),
        verification_mode=getattr(args, "verification_mode", None),
        enable_image_enhancement=getattr(args, "image_enhancement", None),
        enable_table_region_crop=getattr(args, "table_region_crop", None),
        enable_local_rerecognition=getattr(args, "local_rerecognition", None),
        local_rerecognition_max_attempts=getattr(args, "local_rerecognition_max_attempts", None),
    )
    config = load_config(cli_overrides=overrides)

    try:
        if args.command == "run":
            active_transport = transport or BailianOpenAITransport(
                base_url=config.bailian_base_url,
                api_key=config.api_key,
            )
            summary = run_pipeline(
                config=config,
                transport=active_transport,
                selected_ids=_parse_ids(args.ids),
                run_id=args.run_id,
                export=not args.no_export,
                allow_partial=args.allow_partial,
                output_path=args.output,
                stage=RunStage(args.stage),
                resume=args.resume,
            )
            if summary.status == RunStatus.BUDGET_EXCEEDED:
                print(
                    f"Run {summary.run_id} halted by budget ({summary.budget_exceeded_reason}): "
                    f"{summary.succeeded_count}/{summary.total_questions} ok, "
                    f"{summary.pending_count} pending, "
                    f"calls={summary.calls_used}, cost={summary.cost_cny_used:.6f} CNY. "
                    f"Resume with --run-id {summary.run_id} --resume."
                )
                return EXIT_BUDGET_EXCEEDED
            if summary.status == RunStatus.INTERRUPTED:
                print(
                    f"Run {summary.run_id} interrupted: "
                    f"{summary.succeeded_count}/{summary.total_questions} ok, "
                    f"{summary.pending_count} pending. "
                    f"Resume with --run-id {summary.run_id} --resume."
                )
                return EXIT_INTERRUPTED
            if summary.status == RunStatus.STAGE1_COMPLETED:
                print(
                    f"Run {summary.run_id} Stage 1 documents: "
                    f"{summary.cached_document_count} cached, "
                    f"{summary.failed_count} failed, "
                    f"calls={summary.calls_used}, cost={summary.cost_cny_used:.6f} CNY."
                )
                return EXIT_ERROR if summary.failed_count else EXIT_OK

            print(
                f"Run {summary.run_id} finished: "
                f"{summary.succeeded_count}/{summary.total_questions} ok, "
                f"{summary.failed_count} failed, {summary.warnings_count} warnings."
            )
            if summary.submission_result is not None:
                print(
                    f"Exported submission ({summary.submission_result.exported_count}/"
                    f"{summary.submission_result.total_template_count}) to "
                    f"{summary.submission_result.output_path}"
                )
            if summary.stage == RunStage.STAGE2 and args.no_export and summary.failed_count:
                return EXIT_ERROR
            return EXIT_OK

        if args.command == "export":
            res = export_existing_run(
                config=config,
                run_id=args.run_id,
                allow_partial=args.allow_partial,
                output_path=args.output,
            )
            print(
                f"Exported submission ({res.exported_count}/{res.total_template_count}) "
                f"to {res.output_path}"
            )
            return EXIT_OK

        if args.command == "report":
            target_run = _resolve_report_run_ref(args.run_ref, args.run_id)
            report_paths = generate_run_health_report(
                config=config,
                run_id=target_run,
                output_json=args.output_json,
                output_md=args.output_md,
            )
            print(
                f"Generated Health Report for {report_paths.report.run_id}: "
                f"json={report_paths.json_path}, md={report_paths.md_path}"
            )
            return EXIT_OK

        if args.command == "compare":
            comparison = compare_existing_runs(
                config=config,
                run_a=args.run_a,
                run_b=args.run_b,
            )
            rendered = (
                comparison.model_dump_json(indent=2)
                if args.format == "json"
                else render_comparison_markdown(comparison)
            )
            if args.output is not None:
                atomic_write_text(args.output, rendered)
            print(rendered)
            return EXIT_OK
    except (
        SubmissionGateError,
        ComplianceError,
        DatasetSchemaError,
        FileNotFoundError,
        RunResumeError,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
