from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from evaluation_ddi_rag.document_linker.models import LinkedGroupRecord

OutputFormat = Literal["auto", "jsonl", "json"]


def load_sampled_groups(path: Path) -> list[dict[str, Any]]:
    """Load Stage 3 sampled groups from a `.jsonl` or `.json` file.

    Supports:
        - `.jsonl`: Newline-delimited JSON objects, ignoring empty lines.
        - `.json`: A JSON array of group objects.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If file content is malformed JSON or items are not dictionaries.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Sampled groups file does not exist: {path.resolve()}")

    # Determine parser based on suffix or first non-whitespace char
    suffix = path.suffix.lower()

    if suffix == ".json":
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            raise ValueError(
                f"Failed to parse JSON file '{path.resolve()}': {e}"
            ) from e

        if not isinstance(data, list):
            raise TypeError(
                f"Expected top-level JSON list in '{path.resolve()}', got {type(data).__name__}."
            )
        for i, item in enumerate(data, start=1):
            if not isinstance(item, dict):
                raise TypeError(
                    f"Item #{i} in '{path.resolve()}' is not a dict: got {type(item).__name__}."
                )
        return data

    # Default or .jsonl: process line-by-line
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except Exception as e:
                raise ValueError(
                    f"Invalid JSON at line {line_no} in '{path.resolve()}': {e}"
                ) from e

            if not isinstance(item, dict):
                raise TypeError(
                    f"Expected JSON object at line {line_no} in '{path.resolve()}', "
                    f"got {type(item).__name__}."
                )
            records.append(item)

    return records


def write_linked_groups(
    records: Sequence[LinkedGroupRecord],
    output_path: Path,
    fmt: OutputFormat = "auto",
) -> None:
    """Write enriched `LinkedGroupRecord` objects to `.jsonl` or `.json`.

    Args:
        records: Sequence of LinkedGroupRecord objects.
        output_path: Target output path.
        fmt: "auto" (infer from suffix), "jsonl", or "json".
    """
    resolved_fmt = fmt
    if resolved_fmt == "auto":
        suffix = output_path.suffix.lower()
        resolved_fmt = "json" if suffix == ".json" else "jsonl"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if resolved_fmt == "json":
        payload = [rec.to_dict() for rec in records]
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(
                json.dumps(rec.to_dict(), ensure_ascii=False) + "\n" for rec in records
            )
