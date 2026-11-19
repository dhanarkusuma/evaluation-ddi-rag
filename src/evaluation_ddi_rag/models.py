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
