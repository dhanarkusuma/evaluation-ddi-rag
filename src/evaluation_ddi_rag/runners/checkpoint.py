from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evaluation_ddi_rag.runners.base import QARunOutput


class JSONLCheckpoint:
    """Crash-safe, thread-safe append-only JSONL checkpoint writer and loader keyed by query_id."""

    def __init__(self, file_path: Path | str) -> None:
        self.file_path = Path(file_path)
        self._lock = threading.Lock()
        if self.file_path.parent:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)

    def load_completed_query_ids(self, key_field: str = "query_id") -> set[str]:
        """Read all unique completed IDs currently recorded in the checkpoint file."""
        if not self.file_path.exists():
            return set()

        completed: set[str] = set()
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                    if isinstance(record, Mapping) and key_field in record:
                        val = record[key_field]
                        if val is not None:
                            completed.add(str(val))
                except Exception:  # noqa: BLE001, S112
                    continue
        return completed

    def append(self, record: BaseModel | Mapping[str, Any]) -> None:
        """Atomically append a serialized record and force flush/fsync."""
        if isinstance(record, BaseModel):
            payload_str = record.model_dump_json()
        else:
            payload_str = json.dumps(record, ensure_ascii=False)

        with self._lock, open(self.file_path, "a", encoding="utf-8") as f:
            f.write(payload_str + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

    def load_all(self) -> list[dict[str, Any]]:
        """Load all valid JSON lines as dictionaries."""
        if not self.file_path.exists():
            return []

        records: list[dict[str, Any]] = []
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        records.append(parsed)
                except Exception:  # noqa: BLE001, S112
                    continue
        return records

    def load_qa_outputs(self, *, deduplicate: bool = True) -> list[QARunOutput]:
        """Load and parse completed `QARunOutput` records (last-write-wins by `query_id` when deduplicated)."""
        records = self.load_all()
        if not deduplicate:
            results: list[QARunOutput] = []
            for r in records:
                try:
                    results.append(QARunOutput.model_validate(r))
                except Exception:  # noqa: BLE001, S112
                    continue
            return results

        by_query_id: dict[str, QARunOutput] = {}
        for r in records:
            try:
                parsed = QARunOutput.model_validate(r)
                if parsed.query_id in by_query_id:
                    # Preserve latest record while keeping latest position deterministic
                    del by_query_id[parsed.query_id]
                by_query_id[parsed.query_id] = parsed
            except Exception:  # noqa: BLE001, S112
                continue
        return list(by_query_id.values())
