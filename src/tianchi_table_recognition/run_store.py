"""Run-isolated checkpoint persistence and resume state loader."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError

from tianchi_table_recognition.io_utils import atomic_write_text
from tianchi_table_recognition.models import QuestionResult

RESULTS_ADAPTER = TypeAdapter(dict[str, QuestionResult])


class _InvalidatedCheckpoints(BaseModel):
    invalidated_ids: list[str]


_CHECKPOINT_ADAPTER = TypeAdapter(QuestionResult | _InvalidatedCheckpoints)


class RunResumeError(ValueError):
    """Raised when --resume is invoked without a valid existing Run."""


@dataclass(frozen=True)
class RunUsage:
    """Known cumulative usage, including historical usage without audit entries."""

    calls_used: int = 0
    cost_cny_used: float = 0.0
    unlogged_calls: int = 0
    unlogged_cost_cny: float = 0.0

    @classmethod
    def from_ledger(
        cls, meta: Mapping[str, Any], entries: Sequence[Mapping[str, Any]]
    ) -> RunUsage:
        logged_calls = len(entries)
        logged_cost = round(
            sum(float(entry.get("estimated_cost_cny") or 0) for entry in entries), 8
        )
        baseline = meta.get("usage_before_ledger") or {}
        # Metadata can be newer than a partial ledger, or older than entries written
        # after the last checkpoint. The persisted gap must survive either case.
        calls = max(
            int(meta.get("calls_used") or 0), logged_calls + int(baseline.get("calls_used") or 0)
        )
        cost = max(
            float(meta.get("cost_cny_used") or 0),
            logged_cost + float(baseline.get("cost_cny_used") or 0),
        )
        return cls(calls, round(cost, 8), calls - logged_calls, round(cost - logged_cost, 8))


def is_question_completed(result: QuestionResult | None) -> bool:
    """Return True when a checkpointed QuestionResult is complete and valid."""
    return (
        result is not None
        and result.status == "ok"
        and result.answer is not None
        and not result.validation_errors
    )


class RunStore:
    """Thread-safe Run directory manager for metadata, checkpoints, and results."""

    def __init__(self, run_dir: Path) -> None:
        self._run_dir = run_dir
        self._lock = threading.Lock()

    @property
    def run_dir(self) -> Path:
        """Root directory for this Run."""
        return self._run_dir

    @property
    def meta_path(self) -> Path:
        """Path to Run metadata JSON."""
        return self._run_dir / "run_meta.json"

    @property
    def results_path(self) -> Path:
        """Path to consolidated Run results JSON."""
        return self._run_dir / "results.json"

    @property
    def checkpoints_path(self) -> Path:
        """Path to append-only per-Question JSONL checkpoints."""
        return self._run_dir / "checkpoints.jsonl"

    @property
    def ledger_path(self) -> Path:
        """Path to Run-isolated model audit ledger."""
        return self._run_dir / "audit_ledger.jsonl"

    @property
    def health_report_json_path(self) -> Path:
        """Path to machine-readable JSON Health Report."""
        return self._run_dir / "health_report.json"

    @property
    def health_report_md_path(self) -> Path:
        """Path to human-readable Markdown Health Report."""
        return self._run_dir / "health_report.md"

    def exists(self) -> bool:
        """Return True if any Run state file exists in run_dir."""
        return (
            self.meta_path.is_file()
            or self.results_path.is_file()
            or self.checkpoints_path.is_file()
        )

    def load_meta(self) -> dict[str, Any] | None:
        """Load run_meta.json if present."""
        if not self.meta_path.is_file():
            return None
        loaded = json.loads(self.meta_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None

    def save_meta(self, meta: Mapping[str, Any]) -> Path:
        """Atomically persist run_meta.json."""
        with self._lock:
            self._run_dir.mkdir(parents=True, exist_ok=True)
            return atomic_write_text(
                self.meta_path,
                json.dumps(dict(meta), ensure_ascii=False, indent=2),
            )

    def reset_for_fresh_run(self) -> None:
        """Remove stale Run state files before starting a fresh non-resume Run."""
        with self._lock:
            self.checkpoints_path.unlink(missing_ok=True)
            self.results_path.unlink(missing_ok=True)
            self.ledger_path.unlink(missing_ok=True)
            self.health_report_json_path.unlink(missing_ok=True)
            self.health_report_md_path.unlink(missing_ok=True)

    def _read_ledger_entries_unlocked(self) -> list[dict[str, Any]]:
        if not self.ledger_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for raw_line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict):
                entries.append(entry)
        return entries

    def load_ledger_entries(self) -> list[dict[str, Any]]:
        """Load valid dict entries from audit_ledger.jsonl, skipping malformed lines."""
        with self._lock:
            return self._read_ledger_entries_unlocked()

    def load_prior_usage(self, meta: Mapping[str, Any] | None = None) -> tuple[int, float]:
        """Recover cumulative calls and estimated cost from the available Run records."""
        usage = RunUsage.from_ledger(meta or {}, self.load_ledger_entries())
        return usage.calls_used, usage.cost_cny_used

    def _append_checkpoint(self, record: QuestionResult | _InvalidatedCheckpoints) -> None:
        line = record.model_dump_json().encode() + b"\n"
        with self._lock:
            self._run_dir.mkdir(parents=True, exist_ok=True)
            with self.checkpoints_path.open("a+b") as fh:
                if fh.tell():
                    fh.seek(-1, os.SEEK_END)
                    if fh.read(1) != b"\n":
                        # Separate a truncated crash tail from the next valid record.
                        line = b"\n" + line
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def record_result(self, result: QuestionResult) -> None:
        """Append and fsync a single QuestionResult checkpoint line."""
        self._append_checkpoint(result)

    def invalidate_results(self, question_ids: list[str]) -> None:
        """Retire stale results even if the Run stops before writing replacements."""
        self._append_checkpoint(_InvalidatedCheckpoints(invalidated_ids=question_ids))

    def load_results(self) -> dict[str, QuestionResult]:
        """Reconstruct QuestionResult map from results.json overlaid with checkpoints.jsonl."""
        with self._lock:
            merged: dict[str, QuestionResult] = {}
            if self.results_path.is_file():
                merged.update(
                    RESULTS_ADAPTER.validate_json(self.results_path.read_text(encoding="utf-8"))
                )
            if self.checkpoints_path.is_file():
                for raw_line in self.checkpoints_path.read_bytes().splitlines():
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        item = _CHECKPOINT_ADAPTER.validate_json(stripped)
                    except (ValidationError, ValueError):
                        # Ignore truncated trailing line caused by an abrupt process kill.
                        continue
                    if isinstance(item, _InvalidatedCheckpoints):
                        for qid in item.invalidated_ids:
                            merged.pop(qid, None)
                    else:
                        merged[item.question_id] = item
            return merged

    def flush_results(
        self,
        results_by_id: Mapping[str, QuestionResult],
        ordered_ids: Sequence[str] = (),
    ) -> Path:
        """Atomically write consolidated results.json in deterministic Question ID order."""
        ordered: dict[str, QuestionResult] = {}
        for qid in ordered_ids:
            if qid in results_by_id:
                ordered[qid] = results_by_id[qid]
        for qid, res in results_by_id.items():
            if qid not in ordered:
                ordered[qid] = res

        with self._lock:
            self._run_dir.mkdir(parents=True, exist_ok=True)
            serialized = RESULTS_ADAPTER.dump_json(ordered, indent=2).decode("utf-8")
            return atomic_write_text(self.results_path, serialized)
