from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from evaluation_ddi_rag.models import EvalEntity

SamplingType = Literal[
    "one_interaction",
    "chained_interaction",
    "mixed_complexity",
    "high_level_full_brand_alias",
]

PairTopology = Literal[
    "pair",
    "one_interaction_multi",
    "open_chain",
    "triangle",
]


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
    """Deterministic configuration for Stage 3 sampling stages (stages 1-4)."""

    seed: int = 42

    # Stage 1: Canonical single-interaction (N=2 pair, N=3 pair+distractor)
    n_one_interaction: int = 100
    n_one_interaction_multi: int = 50

    # Stage 2: Canonical chained interaction (N=3 only)
    n_chained_open: int = 50
    n_chained_triangle: int = 50

    # Stage 3: Mixed surface (1 Canonical + rest Alias; N=2 & N=3)
    n_mixed_pairs: int = 50
    n_mixed_one_interaction_multi: int = 25
    n_mixed_open: int = 25
    n_mixed_triangle: int = 25

    # Stage 4: Full alias (100% Brand / Synonym / Product; N=2 & N=3)
    n_high_level_pairs: int = 50
    n_high_level_one_interaction_multi: int = 25
    n_high_level_open: int = 25
    n_high_level_triangle: int = 25
