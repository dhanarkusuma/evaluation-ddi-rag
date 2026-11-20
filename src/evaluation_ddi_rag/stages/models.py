from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from evaluation_ddi_rag.models import EvalEntity, SeverityLevel

SamplingType = Literal[
    "one_interaction",
    "chained_interaction",
    "mixed_complexity",
    "high_level_full_brand_alias",
]

PairTopology = Literal["pair", "open_chain", "triangle", "chain_4"]


@dataclass(frozen=True, slots=True)
class SampledGroup:
    """Immutable intermediate output produced by Stage 3 samplers (stages 1-4)."""

    base_group_id: str
    sampling_type: SamplingType
    topology: PairTopology
    entities: tuple[EvalEntity, ...]
    interacting_pairs: tuple[tuple[str, str], ...]
    non_interacting_pairs: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_group_id": self.base_group_id,
            "sampling_type": self.sampling_type,
            "topology": self.topology,
            "entities": [e.to_dict() for e in self.entities],
            "interacting_pairs": [list(p) for p in self.interacting_pairs],
            "non_interacting_pairs": [list(p) for p in self.non_interacting_pairs],
        }


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Deterministic configuration for Stage 3 sampling construction."""

    seed: int = 42
    n_one_interaction: int = 100
    n_chained_open: int = 50
    n_chained_triangle: int = 50
    n_chained_4: int = 0
    severity_ratios: tuple[tuple[SeverityLevel, float], ...] = (
        ("Major", 0.35),
        ("Moderate", 0.35),
        ("Minor", 0.15),
        ("Unknown", 0.15),
    )
    min_pin_pair_ratio: float = 0.15
    max_entity_appearances: int = 10
    require_counterfactual_surface: bool = True
    max_attempts: int = 100_000
