from __future__ import annotations

import collections
import math
import random

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.models import SeverityLevel
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner


class OneInteractionSampler:
    """Stage 1: Sample pairwise one-interaction groups (N = 2, Canonical).

    Draws interacting drug pairs stratified across DDInter severity levels
    (Major, Moderate, Minor, Unknown) and pair types (IN-IN, IN-PIN, PIN-PIN),
    enforcing max entity appearance caps and counterfactual surface eligibility.
    """

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        surface_assigner: SurfaceAssigner,
        config: SamplingConfig | None = None,
    ) -> None:
        self.ddi_fetcher = ddi_fetcher
        self.surface_assigner = surface_assigner
        self.config = config or SamplingConfig()

    def _compute_severity_quotas(self) -> dict[SeverityLevel, int]:
        """Compute exact integer quotas for each severity level summing to n_one_interaction."""
        raw: dict[SeverityLevel, float] = {
            sev: ratio * self.config.n_one_interaction
            for sev, ratio in self.config.severity_ratios
        }
        quotas: dict[SeverityLevel, int] = {sev: int(v) for sev, v in raw.items()}
        remainder = self.config.n_one_interaction - sum(quotas.values())
        by_frac: list[SeverityLevel] = sorted(
            raw,
            key=lambda s: raw[s] - quotas[s],
            reverse=True,
        )
        for s in by_frac[:remainder]:
            quotas[s] += 1

        return quotas

    def sample(self) -> list[SampledGroup]:
        """Execute deterministic stratified sampling of one-interaction pairs."""
        rng = random.Random(self.config.seed)
        severity_quotas = self._compute_severity_quotas()
        target_pin_total = math.ceil(
            self.config.n_one_interaction * self.config.min_pin_pair_ratio
        )

        pin_candidates: dict[SeverityLevel, list[tuple[str, str]]] = {
            s: [] for s in severity_quotas
        }
        in_candidates: dict[SeverityLevel, list[tuple[str, str]]] = {
            s: [] for s in severity_quotas
        }

        # Partition candidate pairs by severity and PIN/IN type
        for a, b in self.ddi_fetcher.iter_ddi_pairs():
            if self.config.require_counterfactual_surface and not (
                self.surface_assigner.can_support_high_level(a)
                and self.surface_assigner.can_support_high_level(b)
            ):
                continue

            facts = self.ddi_fetcher.get_ddi(a, b)
            if not facts:
                continue

            sev = facts[0].severity
            if sev not in severity_quotas:
                continue

            pair_type = self.ddi_fetcher.get_pair_type(a, b)
            if pair_type != "IN-IN":
                pin_candidates[sev].append((a, b))
            else:
                in_candidates[sev].append((a, b))

        # Deterministically shuffle all candidate buckets
        for sev in severity_quotas:
            rng.shuffle(pin_candidates[sev])
            rng.shuffle(in_candidates[sev])

        entity_counts: dict[str, int] = collections.defaultdict(int)
        selected_pairs: list[tuple[str, str]] = []
        selected_by_sev: dict[SeverityLevel, int] = collections.defaultdict(int)
        pin_count = 0

        # Sub-target PINs per severity proportional to severity quota
        pin_target_by_sev: dict[SeverityLevel, int] = {
            sev: math.ceil(quota * self.config.min_pin_pair_ratio)
            for sev, quota in severity_quotas.items()
        }

        def _try_add(
            cand: tuple[str, str], sev: SeverityLevel, is_pin: bool, enforce_cap: bool
        ) -> bool:
            nonlocal pin_count
            a, b = cand
            if selected_by_sev[sev] >= severity_quotas[sev]:
                return False
            if enforce_cap and (
                entity_counts[a] >= self.config.max_entity_appearances
                or entity_counts[b] >= self.config.max_entity_appearances
            ):
                return False
            selected_pairs.append(cand)
            selected_by_sev[sev] += 1
            entity_counts[a] += 1
            entity_counts[b] += 1
            if is_pin:
                pin_count += 1
            return True

        # Phase 1: Draw PIN pairs up to per-severity PIN sub-targets
        for sev in pin_target_by_sev:
            for pair in list(pin_candidates[sev]):
                if (
                    selected_by_sev[sev] >= severity_quotas[sev]
                    or pin_count >= target_pin_total
                ):
                    break
                if _try_add(pair, sev, is_pin=True, enforce_cap=True):
                    pin_candidates[sev].remove(pair)

        # Phase 2: If pin_count < target_pin_total, draw additional PIN pairs wherever slots exist
        if pin_count < target_pin_total:
            for sev in severity_quotas:
                for pair in list(pin_candidates[sev]):
                    if pin_count >= target_pin_total:
                        break
                    if _try_add(pair, sev, is_pin=True, enforce_cap=True):
                        pin_candidates[sev].remove(pair)

        # Phase 3: Fill remaining severity quotas with IN pairs (then remaining PIN pairs if needed)
        for sev, target_total in severity_quotas.items():
            # First with IN pairs enforcing cap
            for pair in list(in_candidates[sev]):
                if selected_by_sev[sev] >= target_total:
                    break
                if _try_add(pair, sev, is_pin=False, enforce_cap=True):
                    in_candidates[sev].remove(pair)

            # Then with PIN pairs enforcing cap if IN pairs ran out
            if selected_by_sev[sev] < target_total:
                for pair in list(pin_candidates[sev]):
                    if selected_by_sev[sev] >= target_total:
                        break
                    if _try_add(pair, sev, is_pin=True, enforce_cap=True):
                        pin_candidates[sev].remove(pair)

            # Fallback relaxing cap if bucket is exhausted under cap
            if selected_by_sev[sev] < target_total:
                for pair in list(in_candidates[sev]) + list(pin_candidates[sev]):
                    if selected_by_sev[sev] >= target_total:
                        break
                    is_p = pair in pin_candidates[sev]
                    _try_add(pair, sev, is_pin=is_p, enforce_cap=False)

        # Construct SampledGroup objects
        sampled_groups: list[SampledGroup] = []
        for idx, (a, b) in enumerate(selected_pairs, 1):
            entity_a = self.surface_assigner.assign_canonical(a)
            entity_b = self.surface_assigner.assign_canonical(b)
            entities = tuple(
                sorted([entity_a, entity_b], key=lambda e: e.canonical_name)
            )
            sampled_groups.append(
                SampledGroup(
                    base_group_id=f"pair_{idx:04d}",
                    sampling_type="one_interaction",
                    topology="pair",
                    entities=entities,
                    interacting_pairs=((min(a, b), max(a, b)),),
                    non_interacting_pairs=(),
                )
            )

        return sampled_groups
