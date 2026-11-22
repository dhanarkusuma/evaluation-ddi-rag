from __future__ import annotations

import collections
import itertools
import math
import random
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.models import EvalEntity, SeverityLevel
from evaluation_ddi_rag.stages.models import PairTopology


@dataclass(frozen=True, slots=True)
class RawTopologyGroup:
    """Internal intermediate topology container before surface-form assignment."""

    topology: PairTopology
    rxcuis: tuple[str, ...]
    interacting_pairs: tuple[tuple[str, str], ...]
    non_interacting_pairs: tuple[tuple[str, str], ...]


def build_canonical_entity(ddi_fetcher: DDIFetcher, rxcui: str) -> EvalEntity:
    """Construct a Canonical EvalEntity from ddi_fetcher's substance concept table."""
    concept = ddi_fetcher.buffer.rxcui_to_substance_concept.get(rxcui)
    cname = concept.name if concept is not None else ""
    return EvalEntity(
        canonical_name=cname,
        rxcui=rxcui,
        surface_form=cname,
        entity_type="Canonical",
    )


def derive_stage_rng(seed: int, stage_name: str) -> random.Random:
    """Derive deterministic, stage-namespaced random generator."""
    return random.Random(f"{seed}:{stage_name}")


def compute_severity_quotas(
    n_pairs: int,
    severity_ratios: tuple[tuple[SeverityLevel, float], ...],
) -> dict[SeverityLevel, int]:
    """Compute exact integer quotas for each severity level summing to n_pairs."""
    # calculate the severity level distribution based on the configured
    # ratios and the number of pairs per stage
    raw: dict[SeverityLevel, float] = {
        sev: ratio * n_pairs for sev, ratio in severity_ratios
    }

    # parse the severity level distribution into int type
    quotas: dict[SeverityLevel, int] = {sev: int(v) for sev, v in raw.items()}

    # get remaining pairs
    # by subtract total number of pairs with total distribution
    remainder = n_pairs - sum(quotas.values())

    # sort by desc: from the largest fractional difference between
    # the ratio-based allocation and the integer quota
    by_frac: list[SeverityLevel] = sorted(
        raw,
        key=lambda s: raw[s] - quotas[s],
        reverse=True,
    )
    # fill the remaining pairs quota
    for s in by_frac[:remainder]:
        quotas[s] += 1
    return quotas


def sample_stratified_pairs(
    ddi_fetcher: DDIFetcher,
    n_pairs: int,
    *,
    severity_ratios: tuple[tuple[SeverityLevel, float], ...],
    min_pin_pair_ratio: float,
    max_entity_appearances: int,
    rng: random.Random,
    pair_filter: Callable[[str, str], bool] | None = None,
    exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
) -> list[RawTopologyGroup]:
    """Sample pairwise N = 2 interacting groups stratified across severities and PIN/IN types."""
    if n_pairs <= 0:
        return []

    severity_quotas = compute_severity_quotas(n_pairs, severity_ratios)
    target_pin_total = math.ceil(n_pairs * min_pin_pair_ratio)

    # prepare slots for PIN and IN
    pin_candidates: dict[SeverityLevel, list[tuple[str, str]]] = {
        s: [] for s in severity_quotas
    }
    in_candidates: dict[SeverityLevel, list[tuple[str, str]]] = {
        s: [] for s in severity_quotas
    }

    # Partition candidate pairs by severity and PIN/IN type
    for a, b in ddi_fetcher.iter_ddi_pairs():
        if exclude_group_keys is not None and frozenset({a, b}) in exclude_group_keys:
            continue

        # execute pair_filer, used for additional checking
        # e.g.
        if pair_filter is not None and not pair_filter(a, b):
            continue

        facts = ddi_fetcher.get_ddi(a, b)
        if not facts:
            continue

        sev = facts[0].severity
        if sev not in severity_quotas:
            continue

        pair_type = ddi_fetcher.get_pair_type(a, b)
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

    pin_target_by_sev: dict[SeverityLevel, int] = {
        sev: math.ceil(quota * min_pin_pair_ratio)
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
            entity_counts[a] >= max_entity_appearances
            or entity_counts[b] >= max_entity_appearances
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

    return [
        RawTopologyGroup(
            topology="pair",
            rxcuis=tuple(sorted([a, b])),
            interacting_pairs=((min(a, b), max(a, b)),),
            non_interacting_pairs=(),
        )
        for a, b in selected_pairs
    ]


def sample_one_interaction_multi(
    ddi_fetcher: DDIFetcher,
    n_groups: int,
    *,
    drug_sizes: tuple[int, ...],
    severity_ratios: tuple[tuple[SeverityLevel, float], ...],
    min_pin_pair_ratio: float,
    max_entity_appearances: int,
    max_attempts: int,
    rng: random.Random,
    pair_filter: Callable[[str, str], bool] | None = None,
    distractor_filter: Callable[[str], bool] | None = None,
    group_filter: Callable[[tuple[str, ...]], bool] | None = None,
    exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
) -> list[RawTopologyGroup]:
    """Sample N > 2 one-interaction groups (1 interacting pair + N-2 hard distractors)."""
    if n_groups <= 0:
        return []

    severity_quotas = compute_severity_quotas(n_groups, severity_ratios)
    target_pin_total = math.ceil(n_groups * min_pin_pair_ratio)

    pin_candidates: dict[SeverityLevel, list[tuple[str, str]]] = {
        s: [] for s in severity_quotas
    }
    in_candidates: dict[SeverityLevel, list[tuple[str, str]]] = {
        s: [] for s in severity_quotas
    }

    for a, b in ddi_fetcher.iter_ddi_pairs():
        if pair_filter and not pair_filter(a, b):
            continue
        facts = ddi_fetcher.get_ddi(a, b)
        if not facts:
            continue
        sev = facts[0].severity
        if sev not in severity_quotas:
            continue
        pair_type = ddi_fetcher.get_pair_type(a, b)
        if pair_type != "IN-IN":
            pin_candidates[sev].append((a, b))
        else:
            in_candidates[sev].append((a, b))

    for sev in severity_quotas:
        rng.shuffle(pin_candidates[sev])
        rng.shuffle(in_candidates[sev])

    eligible_distractors = [
        r
        for r in sorted(ddi_fetcher.ddi_participants)
        if distractor_filter is None or distractor_filter(r)
    ]

    selected_groups: list[RawTopologyGroup] = []
    entity_counts: dict[str, int] = collections.defaultdict(int)
    seen_groups: set[frozenset[str]] = set()
    selected_by_sev: dict[SeverityLevel, int] = collections.defaultdict(int)
    pin_count = 0
    size_cycle = itertools.cycle(drug_sizes)

    def _try_expand_pair(
        cand: tuple[str, str], sev: SeverityLevel, is_pin: bool, enforce_cap: bool
    ) -> bool:
        nonlocal pin_count
        a, b = cand
        if selected_by_sev[sev] >= severity_quotas[sev]:
            return False
        if enforce_cap and (
            entity_counts[a] >= max_entity_appearances
            or entity_counts[b] >= max_entity_appearances
        ):
            return False
        if ddi_fetcher.root_in(a) == ddi_fetcher.root_in(b):
            return False

        target_size = next(size_cycle)
        group = [a, b]
        roots = {ddi_fetcher.root_in(a), ddi_fetcher.root_in(b)}

        cands = [
            d
            for d in eligible_distractors
            if d not in group
            and ddi_fetcher.root_in(d) not in roots
            and (not enforce_cap or entity_counts[d] < max_entity_appearances)
        ]
        rng.shuffle(cands)

        for d in cands:
            if len(group) == target_size:
                break
            if ddi_fetcher.root_in(d) in roots:
                continue
            if all(ddi_fetcher.is_non_interacting_pair(x, d) for x in group):
                group.append(d)
                roots.add(ddi_fetcher.root_in(d))

        if len(group) != target_size:
            return False

        group_key = frozenset(group)
        if group_key in seen_groups or (
            exclude_group_keys is not None and group_key in exclude_group_keys
        ):
            return False

        if group_filter is not None and not group_filter(tuple(group)):
            return False

        # Build non-interacting pairs
        non_inter = []
        for x_idx in range(target_size):
            for y_idx in range(x_idx + 1, target_size):
                x, y = group[x_idx], group[y_idx]
                if (x == a and y == b) or (x == b and y == a):
                    continue
                non_inter.append((min(x, y), max(x, y)))

        seen_groups.add(group_key)
        for x in group:
            entity_counts[x] += 1
        selected_by_sev[sev] += 1
        if is_pin:
            pin_count += 1

        selected_groups.append(
            RawTopologyGroup(
                topology="one_interaction_multi",
                rxcuis=tuple(sorted(group)),
                interacting_pairs=((min(a, b), max(a, b)),),
                non_interacting_pairs=tuple(sorted(non_inter)),
            )
        )
        return True

    pin_target_by_sev: dict[SeverityLevel, int] = {
        sev: math.ceil(quota * min_pin_pair_ratio)
        for sev, quota in severity_quotas.items()
    }

    # Phase 1: Draw PIN pairs up to per-severity PIN sub-targets
    for sev in pin_target_by_sev:
        for pair in list(pin_candidates[sev]):
            if (
                selected_by_sev[sev] >= severity_quotas[sev]
                or pin_count >= target_pin_total
            ):
                break
            if _try_expand_pair(pair, sev, is_pin=True, enforce_cap=True):
                pin_candidates[sev].remove(pair)

    # Phase 2: If pin_count < target_pin_total, draw additional PIN pairs wherever slots exist
    if pin_count < target_pin_total:
        for sev in severity_quotas:
            for pair in list(pin_candidates[sev]):
                if pin_count >= target_pin_total:
                    break
                if _try_expand_pair(pair, sev, is_pin=True, enforce_cap=True):
                    pin_candidates[sev].remove(pair)

    # Phase 3: Fill remaining severity quotas with IN pairs (then remaining PIN pairs if needed)
    for sev, target_total in severity_quotas.items():
        for pair in list(in_candidates[sev]):
            if selected_by_sev[sev] >= target_total:
                break
            if _try_expand_pair(pair, sev, is_pin=False, enforce_cap=True):
                in_candidates[sev].remove(pair)

        if selected_by_sev[sev] < target_total:
            for pair in list(pin_candidates[sev]):
                if selected_by_sev[sev] >= target_total:
                    break
                if _try_expand_pair(pair, sev, is_pin=True, enforce_cap=True):
                    pin_candidates[sev].remove(pair)

        if selected_by_sev[sev] < target_total:
            for pair in list(in_candidates[sev]) + list(pin_candidates[sev]):
                if selected_by_sev[sev] >= target_total:
                    break
                is_p = pair in pin_candidates[sev]
                _try_expand_pair(pair, sev, is_pin=is_p, enforce_cap=False)

    if len(selected_groups) < n_groups:
        raise RuntimeError(
            f"Failed to sample required {n_groups} one_interaction_multi groups "
            f"(collected {len(selected_groups)})."
        )

    return selected_groups


def sample_chained_topologies(
    ddi_fetcher: DDIFetcher,
    *,
    n_open: int,
    n_triangle: int,
    max_entity_appearances: int,
    max_attempts: int,
    rng: random.Random,
    n_chained_multi: int = 0,
    chained_multi_sizes: tuple[int, ...] = (),
    substance_filter: Callable[[str], bool] | None = None,
    group_filter: Callable[[tuple[str, ...]], bool] | None = None,
    exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
) -> list[RawTopologyGroup]:
    """Sample N = 3 open chains and triangles, plus optional N >= 4 chained_multi groups."""
    selected_groups: list[RawTopologyGroup] = []
    entity_counts: dict[str, int] = collections.defaultdict(int)
    seen_groups: set[frozenset[str]] = set()

    eligible_hubs = [
        r
        for r in sorted(ddi_fetcher.ddi_participants)
        if ddi_fetcher.interaction_count(r) >= 2
        and (substance_filter is None or substance_filter(r))
    ]
    if not eligible_hubs:
        raise RuntimeError("No eligible hubs found for chained topology sampling.")

    # --- Sub-stage: Open Chains (N = 3) ---
    if n_open > 0:
        open_chains_collected = 0
        attempts = 0
        rng.shuffle(eligible_hubs)
        hub_cycle = itertools.cycle(eligible_hubs)

        while open_chains_collected < n_open and attempts < max_attempts:
            attempts += 1
            b = next(hub_cycle)
            if entity_counts[b] >= max_entity_appearances:
                continue

            partners = [
                p
                for p in sorted(ddi_fetcher.get_interacting_partners(b))
                if (substance_filter is None or substance_filter(p))
                and entity_counts[p] < max_entity_appearances
            ]
            if len(partners) < 2:
                continue

            rng.shuffle(partners)
            found = False
            for i in range(len(partners)):
                for j in range(i + 1, len(partners)):
                    a, c = partners[i], partners[j]
                    group_key = frozenset({a, b, c})
                    if group_key in seen_groups or (
                        exclude_group_keys is not None
                        and group_key in exclude_group_keys
                    ):
                        continue

                    root_b = ddi_fetcher.root_in(b)
                    root_a = ddi_fetcher.root_in(a)
                    root_c = ddi_fetcher.root_in(c)
                    if len({root_a, root_b, root_c}) != 3:
                        continue

                    # Verify (A, C) is non-interacting (strictly outside Exclusion Zone)
                    if not ddi_fetcher.is_non_interacting_pair(a, c):
                        continue

                    if group_filter is not None and not group_filter((a, b, c)):
                        continue

                    seen_groups.add(group_key)
                    entity_counts[a] += 1
                    entity_counts[b] += 1
                    entity_counts[c] += 1

                    interacting_pairs = tuple(
                        sorted([(min(a, b), max(a, b)), (min(b, c), max(b, c))])
                    )
                    non_interacting_pairs = ((min(a, c), max(a, c)),)

                    selected_groups.append(
                        RawTopologyGroup(
                            topology="open_chain",
                            rxcuis=tuple(sorted([a, b, c])),
                            interacting_pairs=interacting_pairs,
                            non_interacting_pairs=non_interacting_pairs,
                        )
                    )
                    open_chains_collected += 1
                    found = True
                    break
                if found:
                    break

        if open_chains_collected < n_open:
            raise RuntimeError(
                f"Failed to sample required {n_open} open chains "
                f"(collected {open_chains_collected} after {attempts} attempts)."
            )

    # --- Sub-stage: Closed Triangles (N = 3) ---
    if n_triangle > 0:
        triangles_collected = 0
        attempts = 0
        rng.shuffle(eligible_hubs)
        hub_cycle = itertools.cycle(eligible_hubs)

        while triangles_collected < n_triangle and attempts < max_attempts:
            attempts += 1
            b = next(hub_cycle)
            if entity_counts[b] >= max_entity_appearances:
                continue

            partners = [
                p
                for p in sorted(ddi_fetcher.get_interacting_partners(b))
                if (substance_filter is None or substance_filter(p))
                and entity_counts[p] < max_entity_appearances
            ]
            if len(partners) < 2:
                continue

            rng.shuffle(partners)
            found = False
            for i in range(len(partners)):
                for j in range(i + 1, len(partners)):
                    a, c = partners[i], partners[j]
                    group_key = frozenset({a, b, c})
                    if group_key in seen_groups or (
                        exclude_group_keys is not None
                        and group_key in exclude_group_keys
                    ):
                        continue

                    root_b = ddi_fetcher.root_in(b)
                    root_a = ddi_fetcher.root_in(a)
                    root_c = ddi_fetcher.root_in(c)
                    if len({root_a, root_b, root_c}) != 3:
                        continue

                    # Verify (A, C) interacts
                    if not ddi_fetcher.get_ddi(a, c):
                        continue

                    if group_filter is not None and not group_filter((a, b, c)):
                        continue

                    seen_groups.add(group_key)
                    entity_counts[a] += 1
                    entity_counts[b] += 1
                    entity_counts[c] += 1

                    interacting_pairs = tuple(
                        sorted(
                            [
                                (min(a, b), max(a, b)),
                                (min(b, c), max(b, c)),
                                (min(a, c), max(a, c)),
                            ]
                        )
                    )
                    non_interacting_pairs = ()

                    selected_groups.append(
                        RawTopologyGroup(
                            topology="triangle",
                            rxcuis=tuple(sorted([a, b, c])),
                            interacting_pairs=interacting_pairs,
                            non_interacting_pairs=non_interacting_pairs,
                        )
                    )
                    triangles_collected += 1
                    found = True
                    break
                if found:
                    break

        if triangles_collected < n_triangle:
            raise RuntimeError(
                f"Failed to sample required {n_triangle} triangles "
                f"(collected {triangles_collected} after {attempts} attempts)."
            )

    # --- Sub-stage: Chained Multi (N >= 4, optional) ---
    if n_chained_multi > 0:
        chains_multi_collected = 0
        attempts = 0
        rng.shuffle(eligible_hubs)
        hub_cycle = itertools.cycle(eligible_hubs)
        multi_sizes = chained_multi_sizes or (4,)
        size_cycle = itertools.cycle(multi_sizes)

        while chains_multi_collected < n_chained_multi and attempts < max_attempts:
            attempts += 1
            target_n = next(size_cycle)
            start = next(hub_cycle)
            if entity_counts[start] >= max_entity_appearances:
                continue

            nodes = [start]
            roots = {ddi_fetcher.root_in(start)}
            ok = True

            for _ in range(target_n - 1):
                parent = rng.choice(nodes)
                cands = [
                    p
                    for p in ddi_fetcher.get_interacting_partners(parent)
                    if p not in nodes
                    and (substance_filter is None or substance_filter(p))
                    and ddi_fetcher.root_in(p) not in roots
                    and entity_counts[p] < max_entity_appearances
                ]
                if not cands:
                    ok = False
                    break
                nxt = rng.choice(cands)
                nodes.append(nxt)
                roots.add(ddi_fetcher.root_in(nxt))

            if not ok or len(nodes) != target_n:
                continue

            group_key = frozenset(nodes)
            if group_key in seen_groups or (
                exclude_group_keys is not None and group_key in exclude_group_keys
            ):
                continue

            if group_filter is not None and not group_filter(tuple(nodes)):
                continue

            # Classify all target_n * (target_n - 1) // 2 pairs
            quad_list = sorted(nodes)
            interacting_list: list[tuple[str, str]] = []
            non_interacting_list: list[tuple[str, str]] = []
            ambiguous = False

            for x_idx in range(target_n):
                for y_idx in range(x_idx + 1, target_n):
                    x, y = quad_list[x_idx], quad_list[y_idx]
                    pair = (min(x, y), max(x, y))
                    if ddi_fetcher.get_ddi(x, y):
                        interacting_list.append(pair)
                    elif ddi_fetcher.is_non_interacting_pair(x, y):
                        non_interacting_list.append(pair)
                    else:
                        ambiguous = True
                        break
                if ambiguous:
                    break

            if ambiguous:
                continue

            expected_pairs = target_n * (target_n - 1) // 2
            if len(interacting_list) + len(non_interacting_list) != expected_pairs:
                continue

            if len(interacting_list) < target_n - 1:
                continue

            seen_groups.add(group_key)
            for x in nodes:
                entity_counts[x] += 1

            selected_groups.append(
                RawTopologyGroup(
                    topology="chained_multi",
                    rxcuis=tuple(quad_list),
                    interacting_pairs=tuple(sorted(interacting_list)),
                    non_interacting_pairs=tuple(sorted(non_interacting_list)),
                )
            )
            chains_multi_collected += 1

        if chains_multi_collected < n_chained_multi:
            raise RuntimeError(
                f"Failed to sample required {n_chained_multi} chained_multi groups "
                f"(collected {chains_multi_collected} after {attempts} attempts)."
            )

    return selected_groups
