"""Run-isolated checkpoint persistence and resume state loader."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from tianchi_table_recognition.io_utils import atomic_write_text
from tianchi_table_recognition.models import QuestionResult

RESULTS_ADAPTER = TypeAdapter(dict[str, QuestionResult])


class RunResumeError(ValueError):
    """Raised when --resume is invoked without a valid existing Run."""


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

    def reset_checkpoints(self) -> None:
        """Remove stale checkpoint files before starting a fresh non-resume Run."""
        with self._lock:
            self.checkpoints_path.unlink(missing_ok=True)

    def record_result(self, result: QuestionResult) -> None:
        """Atomically append and fsync a single QuestionResult checkpoint line."""
        line = result.model_dump_json() + "\n"
        with self._lock:
            self._run_dir.mkdir(parents=True, exist_ok=True)
            with self.checkpoints_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def load_results(self) -> dict[str, QuestionResult]:
        """Reconstruct QuestionResult map from results.json overlaid with checkpoints.jsonl."""
        with self._lock:
            merged: dict[str, QuestionResult] = {}
            if self.results_path.is_file():
                merged.update(
                    RESULTS_ADAPTER.validate_json(self.results_path.read_text(encoding="utf-8"))
                )
            if self.checkpoints_path.is_file():
                for raw_line in self.checkpoints_path.read_text(encoding="utf-8").splitlines():
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        item = QuestionResult.model_validate_json(stripped)
                    except (ValidationError, ValueError):
                        # Ignore truncated trailing line caused by an abrupt process kill.
                        continue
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
