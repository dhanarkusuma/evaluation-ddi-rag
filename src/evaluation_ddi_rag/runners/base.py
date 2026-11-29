from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from evaluation_ddi_rag.models import SeverityLevel

PairStatus = Literal["DDI_FOUND", "NO_DDI_FOUND_IN_RETRIEVAL", "UNRESOLVED_ENTITY"]


def encode_pair_key(pair: tuple[str, str]) -> str:
    """Encode a canonical `(a, b)` pair into a deterministic JSON-safe string key."""
    a, b = pair[0].strip(), pair[1].strip()
    lo, hi = (a, b) if a <= b else (b, a)
    return f"{lo}|{hi}"


def decode_pair_key(key: str) -> tuple[str, str]:
    """Decode a `'a|b'` string key back into a canonical `(a, b)` tuple."""
    left, sep, right = key.partition("|")
    if not sep:
        raise ValueError(f"Invalid encoded pair key '{key}' (expected 'a|b').")
    a, b = left.strip(), right.strip()
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Normalized pre-generation output returned by any RAG system adapter."""

    context_text: str
    retrieved_pairs: tuple[tuple[str, str], ...]
    retrieval_latency_ms: float
    linked_rxcuis: tuple[str, ...] = ()
    unresolved_mentions: tuple[str, ...] = ()
    pairwise_statuses: dict[tuple[str, str], PairStatus] = field(default_factory=dict)
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_text": self.context_text,
            "retrieved_pairs": [list(p) for p in self.retrieved_pairs],
            "retrieval_latency_ms": round(self.retrieval_latency_ms, 4),
            "linked_rxcuis": list(self.linked_rxcuis),
            "unresolved_mentions": list(self.unresolved_mentions),
            "pairwise_statuses": {
                encode_pair_key(pair): status
                for pair, status in sorted(self.pairwise_statuses.items())
            },
            "raw_metadata": dict(self.raw_metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RetrievalResult:
        pairs = tuple(
            (
                min(str(p[0]).strip(), str(p[1]).strip()),
                max(str(p[0]).strip(), str(p[1]).strip()),
            )
            for p in data.get("retrieved_pairs", ())
            if len(p) >= 2
        )
        raw_statuses = data.get("pairwise_statuses") or {}
        statuses: dict[tuple[str, str], PairStatus] = {}
        if isinstance(raw_statuses, Mapping):
            for k, v in raw_statuses.items():
                statuses[decode_pair_key(str(k))] = v

        return cls(
            context_text=str(data.get("context_text", "")),
            retrieved_pairs=pairs,
            retrieval_latency_ms=float(data.get("retrieval_latency_ms", 0.0)),
            linked_rxcuis=tuple(str(x).strip() for x in data.get("linked_rxcuis", ())),
            unresolved_mentions=tuple(
                str(x).strip() for x in data.get("unresolved_mentions", ())
            ),
            pairwise_statuses=statuses,
            raw_metadata=dict(data.get("raw_metadata") or {}),
        )


class BaseRAGAdapter(Protocol):
    """Uniform retrieval adapter contract isolating target RAG systems from generator & scorers."""

    system_name: str

    def retrieve(self, query: str) -> RetrievalResult: ...


class LLMInteractionItem(BaseModel):
    """Single predicted DDI record inside the controlled LLM JSON response."""

    model_config = ConfigDict(extra="forbid")

    drug_a: str = Field(..., min_length=1)
    drug_b: str = Field(..., min_length=1)
    severity: SeverityLevel
    interaction_categories: list[str] = Field(default_factory=list)


class LLMOutput(BaseModel):
    """Validated JSON response returned by `SharedLLMGenerator` across all systems."""

    model_config = ConfigDict(extra="forbid")

    has_interaction: bool
    interactions: list[LLMInteractionItem] = Field(default_factory=list)
    answer: str


class RunTelemetry(BaseModel):
    """Per-query latency and token accounting for efficiency evaluation."""

    model_config = ConfigDict(extra="forbid")

    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def end_to_end_latency_ms(self) -> float:
        return self.retrieval_latency_ms + self.generation_latency_ms


class QARunOutput(BaseModel):
    """Cached end-to-end execution record persisted line-by-line in `qa_outputs_{system}.jsonl`."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    system_name: str
    retrieved_context: str
    retrieved_pairs: list[tuple[str, str]] = Field(default_factory=list)
    linked_rxcuis: list[str] = Field(default_factory=list)
    unresolved_mentions: list[str] = Field(default_factory=list)
    pairwise_statuses: dict[str, PairStatus] = Field(default_factory=dict)
    llm_output: LLMOutput | None = None
    parse_error: bool = False
    error_message: str | None = None
    telemetry: RunTelemetry = Field(default_factory=RunTelemetry)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    def decoded_pairwise_statuses(self) -> dict[tuple[str, str], PairStatus]:
        """Return `pairwise_statuses` decoded into canonical `(a, b)` tuple keys."""
        return {
            decode_pair_key(k): status for k, status in self.pairwise_statuses.items()
        }


class JudgeOutput(BaseModel):
    """Validated JSON output produced by the blind LLM-as-a-Judge evaluator."""

    model_config = ConfigDict(extra="forbid")

    extrinsic_hallucination: Literal[0, 1]
    json_consistency: Literal[0, 1]
    rationale: str
