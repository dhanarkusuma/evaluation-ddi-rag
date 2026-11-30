from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.document_linker.models import ResolutionType
from evaluation_ddi_rag.models import EvalEntity, InteractionFact, SeverityLevel
from evaluation_ddi_rag.stages.models import NegativeSubtype, PairTopology, SamplingType


@dataclass(frozen=True, slots=True)
class GroundTruthInteraction:
    """Representation-agnostic clinical DDI ground-truth fact for end-to-end QA evaluation.

    Stores both `sampled_rxcuis` (the exact entities mentioned in the query) and
    `resolved_ddi_rxcuis` (the underlying `ddi_loader` key(s) resolved via Rule 1 / Rule 2
    `IN -> PIN` inheritance) so evaluators handle inherited PIN interactions accurately
    while strictly forbidding upward `PIN -> IN` projection.
    """

    sampled_rxcuis: tuple[str, str]
    resolved_ddi_rxcuis: tuple[tuple[str, str], ...]
    canonical_names: tuple[str, str]
    severity: SeverityLevel
    interaction_categories: tuple[str, ...]
    resolution_type: ResolutionType
    was_retargeted: bool = False
    effective_rxcuis: tuple[str, str] | None = None

    @property
    def facts(self) -> tuple[InteractionFact, ...]:
        """Return structured `InteractionFact` tuples reusing core `models.py` types."""
        return tuple(
            InteractionFact(category=cat, severity=self.severity)
            for cat in self.interaction_categories
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sampled_rxcuis": list(self.sampled_rxcuis),
            "resolved_ddi_rxcuis": [list(pair) for pair in self.resolved_ddi_rxcuis],
            "canonical_names": list(self.canonical_names),
            "severity": self.severity,
            "interaction_categories": list(self.interaction_categories),
            "resolution_type": self.resolution_type,
            "was_retargeted": self.was_retargeted,
        }
        if self.effective_rxcuis is not None:
            payload["effective_rxcuis"] = list(self.effective_rxcuis)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroundTruthInteraction:
        raw_sampled = data["sampled_rxcuis"]
        s_a, s_b = str(raw_sampled[0]).strip(), str(raw_sampled[1]).strip()
        sampled = (s_a, s_b) if s_a < s_b else (s_b, s_a)

        raw_effective = data.get("effective_rxcuis")
        effective: tuple[str, str] | None = None
        if raw_effective is not None and len(raw_effective) == 2:
            e_a, e_b = str(raw_effective[0]).strip(), str(raw_effective[1]).strip()
            effective = (e_a, e_b) if e_a < e_b else (e_b, e_a)

        raw_resolved: Sequence[Sequence[str]] = data.get("resolved_ddi_rxcuis") or [
            sampled
        ]
        resolved_pairs: list[tuple[str, str]] = []
        for pair in raw_resolved:
            r_a, r_b = str(pair[0]).strip(), str(pair[1]).strip()
            resolved_pairs.append((r_a, r_b) if r_a < r_b else (r_b, r_a))

        raw_names = data["canonical_names"]
        names = (str(raw_names[0]).strip(), str(raw_names[1]).strip())

        return cls(
            sampled_rxcuis=sampled,
            resolved_ddi_rxcuis=tuple(resolved_pairs),
            canonical_names=names,
            severity=data["severity"],
            interaction_categories=tuple(
                str(c).strip() for c in data.get("interaction_categories", ())
            ),
            resolution_type=data["resolution_type"],
            was_retargeted=bool(data.get("was_retargeted", False)),
            effective_rxcuis=effective,
        )


@dataclass(frozen=True, slots=True)
class QABenchmarkItem:
    """Single benchmark query record stored in `qa_benchmark.jsonl` (600 queries)."""

    query_id: str
    base_group_id: str
    sampling_type: SamplingType
    topology: PairTopology
    is_negative: bool
    user_query: str
    entities: tuple[EvalEntity, ...]
    ground_truth_interactions: tuple[GroundTruthInteraction, ...]
    non_interacting_pairs: tuple[tuple[str, str], ...] = ()
    negative_subtype: NegativeSubtype | None = None
    k2_expected_doc_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query_id": self.query_id,
            "base_group_id": self.base_group_id,
            "sampling_type": self.sampling_type,
            "topology": self.topology,
            "is_negative": self.is_negative,
            "negative_subtype": self.negative_subtype,
            "user_query": self.user_query,
            "entities": [ent.to_dict() for ent in self.entities],
            "ground_truth_interactions": [
                gt.to_dict() for gt in self.ground_truth_interactions
            ],
            "non_interacting_pairs": [list(p) for p in self.non_interacting_pairs],
        }
        if self.k2_expected_doc_ids:
            payload["k2_expected_doc_ids"] = list(self.k2_expected_doc_ids)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QABenchmarkItem:
        entities = tuple(
            EvalEntity(
                canonical_name=str(e["canonical_name"]).strip(),
                rxcui=str(e["rxcui"]).strip(),
                surface_form=str(e["surface_form"]).strip(),
                entity_type=str(e["entity_type"]).strip(),
            )
            for e in data.get("entities", ())
        )
        gt_interactions = tuple(
            GroundTruthInteraction.from_dict(g)
            for g in data.get("ground_truth_interactions", ())
        )
        non_inter = tuple(
            (min(str(p[0]).strip(), str(p[1]).strip()), max(str(p[0]).strip(), str(p[1]).strip()))
            for p in data.get("non_interacting_pairs", ())
        )
        k2_docs = tuple(
            str(d).strip() for d in data.get("k2_expected_doc_ids", ()) if str(d).strip()
        )
        return cls(
            query_id=str(data["query_id"]).strip(),
            base_group_id=str(data["base_group_id"]).strip(),
            sampling_type=data["sampling_type"],
            topology=data["topology"],
            is_negative=bool(data["is_negative"]),
            negative_subtype=data.get("negative_subtype"),
            user_query=str(data.get("user_query", "")).strip(),
            entities=entities,
            ground_truth_interactions=gt_interactions,
            non_interacting_pairs=non_inter,
            k2_expected_doc_ids=k2_docs,
        )


def load_qa_benchmark(path: str | Path) -> list[QABenchmarkItem]:
    """Read a JSONL benchmark file into sequential `QABenchmarkItem` objects."""
    import json

    items: list[QABenchmarkItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                items.append(QABenchmarkItem.from_dict(json.loads(stripped)))
    return items


def write_qa_benchmark(items: Sequence[QABenchmarkItem], path: str | Path) -> None:
    """Serialize benchmark items to a JSONL file."""
    import json
    from pathlib import Path

    out_p = Path(path)
    if out_p.parent:
        out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it.to_dict(), ensure_ascii=False) + "\n" for it in items)

