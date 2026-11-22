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

PairTopology = Literal[
    "pair",
    "one_interaction_multi",
    "open_chain",
    "triangle",
    "chained_multi",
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
    """Deterministic configuration for independent Stage 3 sampling stages (stages 1-4)."""

    seed: int = 42

    # Multi-drug (> 2) drug-count cardinalities shared across all stages (must all be > 2)
    multi_drug_sizes: tuple[int, ...] = (3, 4)

    # Stage 1: One Interaction (Canonical, pure ddi_loader)
    n_one_interaction: int = 100
    n_one_interaction_multi: int = 50

    # Stage 2: Chained Interaction (Canonical, pure ddi_loader, N = 3 only — no chained_multi)
    n_chained_open: int = 50
    n_chained_triangle: int = 50

    # Stage 3: Mixed Complexity (independent N = 2 and N > 2 sampling over DDIFetcher + REF)
    n_mixed_pairs: int = 50
    n_mixed_one_interaction_multi: int = 25
    n_mixed_open: int = 25
    n_mixed_triangle: int = 25
    n_mixed_chained_multi: int = 15

    # Stage 4: High-Level Full Brand/Alias (independent N = 2 and N > 2 sampling over DDIFetcher + REF)
    n_high_level_pairs: int = 50
    n_high_level_one_interaction_multi: int = 25
    n_high_level_open: int = 25
    n_high_level_triangle: int = 25
    n_high_level_chained_multi: int = 15

    # Shared stratification & cap controls
    severity_ratios: tuple[tuple[SeverityLevel, float], ...] = (
        ("Major", 0.35),
        ("Moderate", 0.35),
        ("Minor", 0.15),
        ("Unknown", 0.15),
    )
    min_pin_pair_ratio: float = 0.15
    max_entity_appearances: int = 10
    max_attempts: int = 100_000

    # Stage 4 lexical-collapse control (strictly scoped to HighLevelSampler)
    require_counterfactual_surface: bool = True

    def __post_init__(self) -> None:
        if not self.multi_drug_sizes or any(k <= 2 for k in self.multi_drug_sizes):
            raise ValueError(
                f"multi_drug_sizes must contain integers strictly > 2, got {self.multi_drug_sizes}."
            )
        has_chained_multi = (
            self.n_mixed_chained_multi > 0 or self.n_high_level_chained_multi > 0
        )
        if has_chained_multi and not any(k >= 4 for k in self.multi_drug_sizes):
            raise ValueError(
                "chained_multi sub-stages require at least one size >= 4 in multi_drug_sizes."
            )
