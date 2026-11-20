from __future__ import annotations

import random
from typing import Sequence

from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner


class MixedComplexitySampler:
    """Stage 3: Sample mixed-complexity groups mirroring Stage 1 and Stage 2 base groups.

    Preserves exact base_group_id, topology, interacting_pairs, and non_interacting_pairs.
    Assigns a mixture of Canonical and Phase 1 non-canonical surface forms (Brand, Product, Synonym).
    Explicit Phase 1 Constraint: Skips precise_ingredient completely (zero PreciseIngredient entities).
    """

    def __init__(
        self,
        surface_assigner: SurfaceAssigner,
        config: SamplingConfig | None = None,
    ) -> None:
        self.surface_assigner = surface_assigner
        self.config = config or SamplingConfig()

    def sample(self, base_groups: Sequence[SampledGroup]) -> list[SampledGroup]:
        """Transform base groups into mixed-complexity groups with counterfactual 1-to-1 mirroring."""
        rng = random.Random(self.config.seed)
        mixed_groups: list[SampledGroup] = []

        pref_cycle_n2 = [
            ("Brand", "Product", "Synonym"),
            ("Product", "Brand", "Synonym"),
            ("Synonym", "Brand", "Product"),
        ]

        for idx, base_group in enumerate(base_groups):
            rxcuis = [e.rxcui for e in base_group.entities]
            n = len(rxcuis)

            if n == 2:
                # 1 Canonical + 1 Non-Canonical
                canonical_idx = rng.randrange(2)
                non_canonical_idx = 1 - canonical_idx
                preferred = pref_cycle_n2[idx % len(pref_cycle_n2)]

                entity_canon = self.surface_assigner.assign_canonical(
                    rxcuis[canonical_idx]
                )
                entity_non_canon = (
                    self.surface_assigner.assign_mixed_non_canonical(
                        rxcuis[non_canonical_idx],
                        rng=rng,
                        preferred_order=preferred,
                    )
                )

                new_entities = tuple(
                    sorted(
                        [entity_canon, entity_non_canon],
                        key=lambda e: e.canonical_name,
                    )
                )

            elif n == 3:
                # 1 Canonical + 1 Brand (preferred) + 1 Product/Synonym
                indices = [0, 1, 2]
                rng.shuffle(indices)
                canonical_idx = indices[0]
                brand_idx = indices[1]
                other_idx = indices[2]

                entity_canon = self.surface_assigner.assign_canonical(
                    rxcuis[canonical_idx]
                )
                entity_brand = self.surface_assigner.assign_mixed_non_canonical(
                    rxcuis[brand_idx],
                    rng=rng,
                    preferred_order=("Brand", "Synonym", "Product"),
                )

                # Alternate between Product and Synonym preference for the third entity
                if idx % 2 == 0:
                    other_pref = ("Product", "Synonym", "Brand")
                else:
                    other_pref = ("Synonym", "Product", "Brand")

                entity_other = self.surface_assigner.assign_mixed_non_canonical(
                    rxcuis[other_idx],
                    rng=rng,
                    preferred_order=other_pref,
                )

                new_entities = tuple(
                    sorted(
                        [entity_canon, entity_brand, entity_other],
                        key=lambda e: e.canonical_name,
                    )
                )

            elif n == 4:
                # 1 Canonical + 1 Brand + 1 Product + 1 Synonym
                indices = [0, 1, 2, 3]
                rng.shuffle(indices)
                canonical_idx = indices[0]
                brand_idx = indices[1]
                prod_idx = indices[2]
                syn_idx = indices[3]

                entity_canon = self.surface_assigner.assign_canonical(
                    rxcuis[canonical_idx]
                )
                entity_brand = self.surface_assigner.assign_mixed_non_canonical(
                    rxcuis[brand_idx],
                    rng=rng,
                    preferred_order=("Brand", "Product", "Synonym"),
                )
                entity_prod = self.surface_assigner.assign_mixed_non_canonical(
                    rxcuis[prod_idx],
                    rng=rng,
                    preferred_order=("Product", "Synonym", "Brand"),
                )
                entity_syn = self.surface_assigner.assign_mixed_non_canonical(
                    rxcuis[syn_idx],
                    rng=rng,
                    preferred_order=("Synonym", "Brand", "Product"),
                )

                new_entities = tuple(
                    sorted(
                        [entity_canon, entity_brand, entity_prod, entity_syn],
                        key=lambda e: e.canonical_name,
                    )
                )

            else:
                # General N: 1 Canonical, others mixed non-canonical
                canonical_idx = rng.randrange(n)
                assigned_entities = []
                for i, rxcui in enumerate(rxcuis):
                    if i == canonical_idx:
                        assigned_entities.append(
                            self.surface_assigner.assign_canonical(rxcui)
                        )
                    else:
                        pref = pref_cycle_n2[(idx + i) % len(pref_cycle_n2)]
                        assigned_entities.append(
                            self.surface_assigner.assign_mixed_non_canonical(
                                rxcui, rng=rng, preferred_order=pref
                            )
                        )
                new_entities = tuple(
                    sorted(assigned_entities, key=lambda e: e.canonical_name)
                )

            mixed_groups.append(
                SampledGroup(
                    base_group_id=base_group.base_group_id,
                    sampling_type="mixed_complexity",
                    topology=base_group.topology,
                    entities=new_entities,
                    interacting_pairs=base_group.interacting_pairs,
                    non_interacting_pairs=base_group.non_interacting_pairs,
                )
            )

        return mixed_groups
