from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

from evaluation_ddi_rag.models import SubstanceTTY

KnowledgeLevel = Literal["K0", "K1", "K2"]
VALID_KNOWLEDGE_LEVELS: frozenset[str] = frozenset({"K0", "K1", "K2"})

DocType = Literal["DDI", "INGREDIENT", "PRODUCT"]
MatchMode = Literal["all", "any"]
DocRole = Literal[
    "ddi_interaction",
    "synonym_bridge",
    "pin_to_in_bridge",
    "product_bridge",
    "brand_bridge",
]
ResolutionType = Literal[
    "IN-IN",
    "IN-PIN-EXPLICIT",
    "IN-PIN-INHERITED",
    "PIN-PIN-EXPLICIT",
    "PIN-PIN-INHERITED-PARTIAL",
    "PIN-PIN-INHERITED",
]


@dataclass(frozen=True, slots=True)
class ResolvedEntity:
    """Entity resolution record capturing sampled vs. surface-narrowed effective RxCUI."""

    rxcui: str
    canonical_name: str
    surface_form: str
    entity_type: str
    sampled_tty: SubstanceTTY
    effective_rxcui: str
    effective_tty: SubstanceTTY
    narrowed_by_surface: bool
    ambiguous_pin_surface: bool


@dataclass(frozen=True, slots=True)
class ExpectedDoc:
    """A validated corpus document expected to be retrieved for a sampled group."""

    doc_id: str
    doc_type: DocType
    role: DocRole
    match_group: str
    match_mode: MatchMode
    entity_ids: tuple[str, ...]
    rxcuis: tuple[str, ...]
    resolution_type: ResolutionType | None = None
    sampled_pair: tuple[str, str] | None = None
    was_retargeted: bool = False
    surface_form: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize ExpectedDoc to a JSON-compatible dictionary."""
        return {
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "role": self.role,
            "match_group": self.match_group,
            "match_mode": self.match_mode,
            "entity_ids": list(self.entity_ids),
            "rxcuis": list(self.rxcuis),
            "resolution_type": self.resolution_type,
            "sampled_pair": list(self.sampled_pair)
            if self.sampled_pair is not None
            else None,
            "was_retargeted": self.was_retargeted,
            "surface_form": self.surface_form,
        }


@dataclass(frozen=True, slots=True)
class LinkedGroupRecord:
    """Non-destructive enrichment of a Stage 3 sampled group with linked expected docs.

    Preserves all original attributes of `raw_group` verbatim and appends
    `knowledge_level` and `expected_docs` upon serialization via `to_dict()`.
    """

    raw_group: dict[str, Any]
    knowledge_level: KnowledgeLevel
    expected_docs: tuple[ExpectedDoc, ...]
    resolved_entities: tuple[ResolvedEntity, ...] = ()
    dual_branch_inherited_count: int = 0
    validation_errors: tuple[str, ...] = ()

    @property
    def base_group_id(self) -> str:
        return str(self.raw_group.get("base_group_id", ""))

    @property
    def expected_doc_ids(self) -> tuple[str, ...]:
        return tuple(doc.doc_id for doc in self.expected_docs)

    @property
    def has_retargeted_interaction(self) -> bool:
        return any(doc.was_retargeted for doc in self.expected_docs)

    def to_dict(self) -> dict[str, Any]:
        """Return a deep copy of `raw_group` enriched with `knowledge_level` and `expected_docs`."""
        payload = copy.deepcopy(self.raw_group)
        payload["knowledge_level"] = self.knowledge_level
        payload["expected_docs"] = [doc.to_dict() for doc in self.expected_docs]
        return payload


@dataclass(frozen=True, slots=True)
class DocumentLinkingSummary:
    """Aggregate audit metrics across a linked evaluation dataset."""

    knowledge_level: KnowledgeLevel
    corpus_doc_count: int
    total_groups: int
    total_expected_docs: int
    counts_by_doc_type: dict[DocType, int]
    counts_by_resolution_type: dict[ResolutionType, int]
    surface_narrowed_entity_count: int
    retargeted_interaction_count: int
    ambiguous_pin_surface_count: int
    dual_branch_inherited_count: int
    validation_error_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metrics to a JSON-compatible dictionary."""
        return {
            "knowledge_level": self.knowledge_level,
            "corpus_doc_count": self.corpus_doc_count,
            "total_groups": self.total_groups,
            "total_expected_docs": self.total_expected_docs,
            "counts_by_doc_type": dict(self.counts_by_doc_type),
            "counts_by_resolution_type": dict(self.counts_by_resolution_type),
            "surface_narrowed_entity_count": self.surface_narrowed_entity_count,
            "retargeted_interaction_count": self.retargeted_interaction_count,
            "ambiguous_pin_surface_count": self.ambiguous_pin_surface_count,
            "dual_branch_inherited_count": self.dual_branch_inherited_count,
            "validation_error_count": self.validation_error_count,
        }
