from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from evaluation_ddi_rag.models import EvalEntity

SamplingType = Literal[
    "one_interaction",
    "chained_interaction",
    "mixed_complexity",
    "high_level_full_brand_alias",
    "negative_interaction",
]

PairTopology = Literal[
    "pair",
    "one_interaction_multi",
    "open_chain",
    "triangle",
    "negative_multi",
]

NegativeSubtype = Literal[
    "hard_in_corpus",
    "two_hop_adversarial",
    "out_of_corpus",
]


@dataclass(frozen=True, slots=True)
class SampledGroup:
    """Immutable intermediate output produced by Stage 3 samplers (stages 1-5)."""

    base_group_id: str
    sampling_type: SamplingType
    topology: PairTopology
    entities: tuple[EvalEntity, ...]
    interacting_pairs: tuple[tuple[str, str], ...]
    non_interacting_pairs: tuple[tuple[str, str], ...]
    negative_subtype: NegativeSubtype | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "base_group_id": self.base_group_id,
            "sampling_type": self.sampling_type,
            "topology": self.topology,
            "entities": [e.to_dict() for e in self.entities],
            "interacting_pairs": [list(p) for p in self.interacting_pairs],
            "non_interacting_pairs": [list(p) for p in self.non_interacting_pairs],
        }
        if self.negative_subtype is not None:
            payload["negative_subtype"] = self.negative_subtype
        return payload


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Deterministic configuration for DDI evaluation dataset sampling."""

    seed: int = 42

    # Stage 1: Canonical single interaction
    n_one_interaction: int = 100
    n_one_interaction_multi: int = 50

    # Stage 2: Canonical chained interaction (N=3)
    n_chained_open: int = 50
    n_chained_triangle: int = 50

    # Stage 3: Mixed surface (1 Canonical + rest Alias)
    n_mixed_pairs: int = 50
    n_mixed_one_interaction_multi: int = 25
    n_mixed_open: int = 25
    n_mixed_triangle: int = 25

    # Stage 4: Full alias (100% Brand / Synonym / Product)
    n_high_level_pairs: int = 50
    n_high_level_one_interaction_multi: int = 25
    n_high_level_open: int = 25
    n_high_level_triangle: int = 25

    # Stage 5 (v0.2.0 QA Benchmark): Stratified negative groups (0 by default for v0.1.0 compatibility)
    n_negative_hard_pair: int = 0
    n_negative_hard_multi: int = 0
    n_negative_two_hop: int = 0
    n_negative_out_of_corpus: int = 0

    @property
    def total_negative(self) -> int:
        """Total number of negative groups configured across all negative buckets."""
        return (
            self.n_negative_hard_pair
            + self.n_negative_hard_multi
            + self.n_negative_two_hop
            + self.n_negative_out_of_corpus
        )

    @classmethod
    def for_qa_benchmark(
        cls,
        *,
        seed: int = 42,
        n_negative: int = 100,
    ) -> SamplingConfig:
        """Build v0.2.0 QA benchmark configuration (500 positive + stratified negatives).

        Allocates `n_negative` using the 40% / 20% / 20% / 20% largest-remainder split:
            - 40% Hard In-Corpus 2-drug `pair`
            - 20% Hard In-Corpus 3-drug `negative_multi`
            - 20% Two-Hop Adversarial 2-drug `pair`
            - 20% Out-of-Corpus 2-drug `pair`
        """
        if n_negative < 0:
            raise ValueError(f"n_negative must be >= 0, got {n_negative}.")

        ratios = (
            ("hard_pair", 0.40),
            ("hard_multi", 0.20),
            ("two_hop", 0.20),
            ("out_of_corpus", 0.20),
        )
        raw = {k: r * n_negative for k, r in ratios}
        quotas = {k: int(v) for k, v in raw.items()}
        remainder = n_negative - sum(quotas.values())
        by_frac = sorted(raw, key=lambda k: raw[k] - quotas[k], reverse=True)
        for k in by_frac[:remainder]:
            quotas[k] += 1

        return cls(
            seed=seed,
            n_negative_hard_pair=quotas["hard_pair"],
            n_negative_hard_multi=quotas["hard_multi"],
            n_negative_two_hop=quotas["two_hop"],
            n_negative_out_of_corpus=quotas["out_of_corpus"],
        )
