from __future__ import annotations

from collections.abc import Set as AbstractSet

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages._topology import (
    derive_stage_rng,
    sample_chains,
    sample_pair_with_distractor,
    sample_pairs,
)
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner

PRIORITY_CYCLE: tuple[tuple[str, str, str], ...] = (
    ("Brand", "Product", "Synonym"),
    ("Product", "Brand", "Synonym"),
    ("Synonym", "Brand", "Product"),
)


class MixedComplexitySampler:
    """Stage 3: Sample mixed-complexity groups (N = 2 and N = 3, 1 Canonical + rest Alias)."""

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        surface_assigner: SurfaceAssigner,
        config: SamplingConfig | None = None,
    ) -> None:
        self.ddi_fetcher = ddi_fetcher
        self.surface_assigner = surface_assigner
        self.config = config or SamplingConfig()

    def sample(
        self,
        *,
        exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
    ) -> list[SampledGroup]:
        """Execute deterministic sampling of mixed complexity groups."""
        rng = derive_stage_rng(self.config.seed, "mixed_complexity")
        sa = self.surface_assigner

        alias_rxcuis = frozenset(
            cui for cui in self.ddi_fetcher.buffer.substance_loader if sa.has_alias(cui)
        )

        raw_pairs = sample_pairs(
            self.ddi_fetcher,
            self.config.n_mixed_pairs,
            rng=rng,
            alias_rxcuis=alias_rxcuis,
            allow_one_canonical=True,
            exclude_group_keys=exclude_group_keys,
        )

        raw_multi = sample_pair_with_distractor(
            self.ddi_fetcher,
            self.config.n_mixed_one_interaction_multi,
            rng=rng,
            alias_rxcuis=alias_rxcuis,
            allow_one_canonical=True,
            exclude_group_keys=exclude_group_keys,
        )

        raw_chained = sample_chains(
            self.ddi_fetcher,
            n_open=self.config.n_mixed_open,
            n_triangle=self.config.n_mixed_triangle,
            rng=rng,
            alias_rxcuis=alias_rxcuis,
            allow_one_canonical=True,
            exclude_group_keys=exclude_group_keys,
        )

        sampled_groups: list[SampledGroup] = []
        for idx, raw in enumerate(raw_pairs + raw_multi + raw_chained, 1):
            rxcuis = list(raw.rxcuis)
            no_alias_indices = [
                i for i, c in enumerate(rxcuis) if c not in alias_rxcuis
            ]
            if len(no_alias_indices) == 1:
                canonical_idx = no_alias_indices[0]
            else:
                canonical_idx = rng.randrange(len(rxcuis))

            assigned = []
            for i, rxcui in enumerate(rxcuis):
                if i == canonical_idx:
                    assigned.append(sa.assign_canonical(rxcui))
                else:
                    prio = PRIORITY_CYCLE[(idx + i) % len(PRIORITY_CYCLE)]
                    assigned.append(sa.assign_alias(rxcui, rng=rng, priority=prio))

            entities = tuple(sorted(assigned, key=lambda e: e.canonical_name))
            sampled_groups.append(
                SampledGroup(
                    base_group_id=f"mixed_{idx:04d}",
                    sampling_type="mixed_complexity",
                    topology=raw.topology,
                    entities=entities,
                    interacting_pairs=raw.interacting_pairs,
                    non_interacting_pairs=raw.non_interacting_pairs,
                )
            )

        return sampled_groups
