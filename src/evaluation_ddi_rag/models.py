from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

SubstanceTTY = Literal["IN", "PIN"]
SeverityLevel = Literal["Major", "Moderate", "Minor", "Unknown"]
SourceCode = Literal["A", "B", "D", "H", "L", "P", "R", "V"]


@dataclass(frozen=True, slots=True)
class CategorySeverity:
    source_code: SourceCode
    category: str
    severity: SeverityLevel


@dataclass(frozen=True, slots=True)
class DDIParticipant:
    """Represents a drug participant in an unresolved DDI record."""

    ddinter_id: str
    drug_name: str
    rxcui: str | None

    @property
    def is_resolved(self) -> bool:
        return self.rxcui is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ddinter_id": self.ddinter_id,
            "drug_name": self.drug_name,
            "rxcui": self.rxcui,
            "is_resolved": self.is_resolved,
        }


@dataclass(frozen=True, slots=True)
class UnresolvedDDIPair:
    """Represents an interaction pair containing at least one unresolved participant."""

    participant_a: DDIParticipant
    participant_b: DDIParticipant
    category_severities: tuple[CategorySeverity, ...]

    @property
    def pair_key(self) -> tuple[str, str]:
        """Canonical tuple key ordered by DDInterID."""
        ida, idb = self.participant_a.ddinter_id, self.participant_b.ddinter_id
        return (ida, idb) if ida < idb else (idb, ida)

    @property
    def name_key(self) -> tuple[str, str]:
        """Canonical tuple key ordered by lowercased drug name."""
        na, nb = (
            self.participant_a.drug_name.lower(),
            self.participant_b.drug_name.lower(),
        )
        return (na, nb) if na < nb else (nb, na)

    def to_dict(self) -> dict[str, Any]:
        return {
            "participant_a": self.participant_a.to_dict(),
            "participant_b": self.participant_b.to_dict(),
            "category_severities": [
                {
                    "source_code": cs.source_code,
                    "category": cs.category,
                    "severity": cs.severity,
                }
                for cs in self.category_severities
            ],
            "pair_key": list(self.pair_key),
            "name_key": list(self.name_key),
        }


@dataclass(frozen=True, slots=True)
class EntitySurfaceProfile:
    rxcui: str
    canonical_name: str
    tty: SubstanceTTY
    root_in_rxcui: str
    brands: tuple[str, ...]
    products: tuple[str, ...]
    precise_ingredients: tuple[str, ...]
    synonyms: tuple[str, ...]

    @property
    def has_non_canonical(self) -> bool:
        return bool(self.brands or self.products or self.precise_ingredients or self.synonyms)


@dataclass(frozen=True, slots=True)
class EvalEntity:
    canonical_name: str
    rxcui: str
    surface_form: str
    entity_type: str

    def to_dict(self) -> dict[str, str]:
        return {
            "canonical_name": self.canonical_name,
            "rxcui": self.rxcui,
            "surface_form": self.surface_form,
            "entity_type": self.entity_type,
        }


@dataclass(frozen=True, slots=True)
class InteractionFact:
    category: str
    severity: SeverityLevel

    def to_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "severity": self.severity,
        }


@dataclass(frozen=True, slots=True)
class RequiredInteraction:
    pair: tuple[str, str]
    interactions: tuple[InteractionFact, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair": list(self.pair),
            "interactions": [i.to_dict() for i in self.interactions],
        }


@dataclass(frozen=True, slots=True)
class EvalSampleRecord:
    query_id: str
    base_group_id: str | None
    sampling_type: str
    query: str
    entities: tuple[EvalEntity, ...]
    required_interactions: tuple[RequiredInteraction, ...]
    non_interacting_pairs: tuple[tuple[str, str], ...]
    expected_has_interaction: bool
    reference_answer: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "base_group_id": self.base_group_id,
            "sampling_type": self.sampling_type,
            "query": self.query,
            "entities": [e.to_dict() for e in self.entities],
            "required_interactions": [r.to_dict() for r in self.required_interactions],
            "non_interacting_pairs": [list(p) for p in self.non_interacting_pairs],
            "expected_has_interaction": self.expected_has_interaction,
            "reference_answer": self.reference_answer,
        }
