from __future__ import annotations

import random
from collections.abc import Sequence

from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner


class HighLevelSampler:
    """Stage 4: Sample high-level full brand/alias groups mirroring Stage 1 and Stage 2 base groups.

    Preserves exact base_group_id, topology, interacting_pairs, and non_interacting_pairs.
    Assigns 100% non-canonical, strictly lexically distinct surface forms:
    enforces canonical_name.lower() not in surface_form.lower().
    Zero Canonical entities and zero PreciseIngredient entities (Phase 1 constraint).
    """

    def __init__(
        self,
        surface_assigner: SurfaceAssigner,
        config: SamplingConfig | None = None,
    ) -> None:
        self.surface_assigner = surface_assigner
        self.config = config or SamplingConfig()

    def sample(self, base_groups: Sequence[SampledGroup]) -> list[SampledGroup]:
        """Transform base groups into high-level groups with counterfactual 1-to-1 mirroring."""
        rng = random.Random(self.config.seed)
        high_level_groups: list[SampledGroup] = []

        for base_group in base_groups:
            assigned_entities = [
                self.surface_assigner.assign_high_level(e.rxcui, rng=rng)
                for e in base_group.entities
            ]
            new_entities = tuple(
                sorted(assigned_entities, key=lambda e: e.canonical_name)
            )

            high_level_groups.append(
                SampledGroup(
                    base_group_id=base_group.base_group_id,
                    sampling_type="high_level_full_brand_alias",
                    topology=base_group.topology,
                    entities=new_entities,
                    interacting_pairs=base_group.interacting_pairs,
                    non_interacting_pairs=base_group.non_interacting_pairs,
                )
            )

        return high_level_groups
