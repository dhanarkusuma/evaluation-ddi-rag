from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")
_EMPTY_LITERAL_TOKENS = frozenset({"nan", "none", "[]"})


def normalize_name(name: str | None) -> str:
    """Normalize drug or ingredient name deterministically (aligned with kg-ddi-qa & ddi-rag).

    Steps:
    1. Handle None, empty strings, and literal 'nan'.
    2. Lowercase all characters.
    3. Collapse internal whitespace runs into a single space.
    4. Strip leading/trailing whitespace and trailing dots.
    """
    if name is None:
        return ""
    text = str(name).strip()
    if not text or text.lower() == "nan":
        return ""
    text = _WHITESPACE_RE.sub(" ", text.lower())
    return text.strip(". \t\r\n")


def parse_composition_dicts(raw_val: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse a serialized Python literal list of dicts and return `(dicts, is_malformed)`."""
    cleaned = raw_val.strip()
    if not cleaned or cleaned.lower() in _EMPTY_LITERAL_TOKENS:
        return [], False
    try:
        parsed = ast.literal_eval(cleaned)
    except (ValueError, SyntaxError):
        return [], True
    if not isinstance(parsed, list):
        return [], True
    return [item for item in parsed if isinstance(item, dict)], False


def extract_composition_rxcuis(items: Sequence[Mapping[str, Any]]) -> frozenset[str]:
    """Extract non-empty, non-'nan' RxCUI strings from parsed composition dictionaries."""
    rxcuis: set[str] = set()
    for item in items:
        cui = str(item.get("rx_cui") or item.get("rxcui", "")).strip()
        if cui and cui.lower() != "nan":
            rxcuis.add(cui)
    return frozenset(rxcuis)


def append_unique_ci(
    bucket: dict[str, list[str]],
    seen_index: dict[str, set[str]],
    key: str,
    value: str,
) -> None:
    """Append `value` to `bucket[key]` if its lowercased form has not been recorded yet."""
    seen = seen_index.setdefault(key, set())
    lowered = value.lower()
    if lowered not in seen:
        seen.add(lowered)
        bucket.setdefault(key, []).append(value)


def freeze_sequence_map(
    mapping: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    """Convert a mapping of mutable string sequences into immutable tuples."""
    return {key: tuple(values) for key, values in mapping.items()}
