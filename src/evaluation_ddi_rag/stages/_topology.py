from __future__ import annotations

import random
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.models import EvalEntity, SeverityLevel
from evaluation_ddi_rag.stages.models import PairTopology

# Fixed severity distribution across all pairwise stages (35% Major, 35% Moderate, 15% Minor, 15% Unknown)
SEVERITY_RATIOS: tuple[tuple[SeverityLevel, float], ...] = (
    ("Major", 0.35),
    ("Moderate", 0.35),
    ("Minor", 0.15),
    ("Unknown", 0.15),
)

# Priority order of pair-type buckets when sampling interacting pairs
BUCKET_ORDER: tuple[str, ...] = (
    "PIN-PIN",
    "IN-PIN-EXPLICIT",
    "IN-PIN-INHERITED",
    "IN-IN",
)


@dataclass(frozen=True, slots=True)
class RawTopologyGroup:
    """Internal intermediate topology container before surface-form assignment.

    Attributes:
        topology: Graph shape ('pair', 'one_interaction_multi', 'open_chain', or 'triangle').
        rxcuis: Sorted tuple of drug RxCUIs in this sampled group (size N=2 or N=3).
        interacting_pairs: Tuple of (rxcui_a, rxcui_b) pairs that have a DDI in DDInter.
        non_interacting_pairs: Tuple of (rxcui_a, rxcui_b) pairs verified to have no DDI.
    """

    topology: PairTopology
    rxcuis: tuple[str, ...]
    interacting_pairs: tuple[tuple[str, str], ...]
    non_interacting_pairs: tuple[tuple[str, str], ...]


def build_canonical_entity(ddi_fetcher: DDIFetcher, rxcui: str) -> EvalEntity:
    """Construct a Canonical EvalEntity from ddi_fetcher's substance concept table.

    Shared by:
        - Stage 1 (OneInteractionSampler)
        - Stage 2 (ChainedInteractionSampler)

    Args:
        ddi_fetcher: Stage 2 DDI lookup engine containing the loaded KnowledgeBuffer.
        rxcui: RxNorm concept ID (IN or PIN) to wrap as a Canonical EvalEntity.

    Returns:
        EvalEntity with surface_form == canonical_name and entity_type == 'Canonical'.
    """
    concept = ddi_fetcher.buffer.rxcui_to_substance_concept.get(rxcui)
    cname = concept.name if concept is not None else ""
    return EvalEntity(
        canonical_name=cname,
        rxcui=rxcui,
        surface_form=cname,
        entity_type="Canonical",
    )


def derive_stage_rng(seed: int, stage_name: str) -> random.Random:
    """Derive a deterministic, stage-namespaced random number generator.

    Shared by all 4 stages so each stage gets its own reproducible random stream
    from a single integer seed.

    Args:
        seed: Base integer seed from SamplingConfig (e.g., 42).
        stage_name: Unique stage identifier ('one_interaction', 'chained_interaction',
            'mixed_complexity', or 'high_level').

    Returns:
        An isolated random.Random instance seeded with '{seed}:{stage_name}'.
    """
    return random.Random(f"{seed}:{stage_name}")


def compute_severity_quotas(n_items: int) -> dict[SeverityLevel, int]:
    """Compute exact integer quotas per severity level summing to n_items.

    Uses the largest-remainder method so integer quotas always add up to n_items.

    Args:
        n_items: Total number of groups/pairs to sample in the current sub-stage.

    Returns:
        Mapping of {'Major': int, 'Moderate': int, 'Minor': int, 'Unknown': int}.
    """
    raw: dict[SeverityLevel, float] = {
        sev: ratio * n_items for sev, ratio in SEVERITY_RATIOS
    }
    quotas: dict[SeverityLevel, int] = {sev: int(v) for sev, v in raw.items()}
    remainder = n_items - sum(quotas.values())
    by_frac = sorted(raw, key=lambda s: raw[s] - quotas[s], reverse=True)
    for s in by_frac[:remainder]:
        quotas[s] += 1
    return quotas


def _satisfies_alias_rule(
    rxcuis: Sequence[str],
    alias_rxcuis: AbstractSet[str] | None,
    allow_one_canonical: bool,
) -> bool:
    """Check whether a candidate drug group has enough drugs with non-canonical aliases.

    How each stage uses these arguments:
        - Stage 1 & Stage 2 (Canonical):
            alias_rxcuis=None -> always returns True (all drugs allowed).
        - Stage 3 (Mixed Complexity: 1 Canonical + N-1 Alias):
            alias_rxcuis=<set of drugs with aliases>, allow_one_canonical=True
            -> requires at least (N - 1) drugs in the group to have an alias.
        - Stage 4 (High-Level Full Alias: N Alias, 0 Canonical):
            alias_rxcuis=<set of drugs with aliases>, allow_one_canonical=False
            -> requires all N drugs in the group to have an alias.

    Args:
        rxcuis: Sequence of drug RxCUIs forming the candidate group (size N=2 or N=3).
        alias_rxcuis: Set of RxCUIs that possess at least one Brand, Synonym, or Product.
            Pass None when sampling pure Canonical stages (Stage 1 & Stage 2).
        allow_one_canonical: If True (Stage 3), 1 drug in the group may lack an alias
            because it will take the Canonical slot. If False (Stage 4), every drug
            must be in alias_rxcuis.

    Returns:
        True if the group satisfies the stage's alias requirement, False otherwise.
    """
    if alias_rxcuis is None:
        return True
    alias_count = sum(1 for c in rxcuis if c in alias_rxcuis)
    required = len(rxcuis) - 1 if allow_one_canonical else len(rxcuis)
    return alias_count >= required


def _collect_pair_buckets(
    ddi_fetcher: DDIFetcher,
    rng: random.Random,
    *,
    alias_rxcuis: AbstractSet[str] | None,
    allow_one_canonical: bool,
    exclude_group_keys: AbstractSet[frozenset[str]] | None,
) -> dict[str, dict[SeverityLevel, list[tuple[str, str]]]]:
    """Partition candidate interacting pairs by pair-type bucket and severity level.

    Builds 4 pair-type buckets:
        1. 'PIN-PIN': Explicit PIN <-> PIN pairs from ddi_loader.
        2. 'IN-PIN-EXPLICIT': Explicit IN <-> PIN pairs from ddi_loader (Rule 1).
        3. 'IN-PIN-INHERITED': Inherited IN <-> PIN pairs (X, Z1) derived from an
           explicit IN <-> IN pair (X, Z) where child PIN Z1 has no explicit (X, Z1)
           record in ddi_loader (Rule 2 fallback inheritance).
        4. 'IN-IN': Explicit IN <-> IN pairs from ddi_loader.

    Args:
        ddi_fetcher: Stage 2 DDI lookup engine.
        rng: Stage random generator used to deterministically shuffle each bucket.
        alias_rxcuis: Optional set of RxCUIs that have non-canonical aliases
            (None for Stage 1; populated for Stage 3 and Stage 4).
        allow_one_canonical: True for Stage 3 (at least 1 of the 2 drugs needs an alias);
            False for Stage 4 (both drugs need an alias).
        exclude_group_keys: Optional set of frozenset({rxcui_a, rxcui_b}) keys already
            used by earlier stages, so we never sample duplicate drug pairs across stages.

    Returns:
        Nested dictionary: buckets[bucket_name][severity] -> shuffled list of (rxcui_a, rxcui_b).
    """
    buckets: dict[str, dict[SeverityLevel, list[tuple[str, str]]]] = {
        b: {sev: [] for sev, _ in SEVERITY_RATIOS} for b in BUCKET_ORDER
    }
    seen_inherited: set[tuple[str, str]] = set()

    for a, b in ddi_fetcher.iter_ddi_pairs():
        if ddi_fetcher.root_in(a) == ddi_fetcher.root_in(b):
            continue
        facts = ddi_fetcher.get_ddi(a, b)
        if not facts:
            continue
        sev = facts[0].severity
        pair_type = ddi_fetcher.get_pair_type(a, b)

        if (
            exclude_group_keys is None or frozenset({a, b}) not in exclude_group_keys
        ) and _satisfies_alias_rule((a, b), alias_rxcuis, allow_one_canonical):
            if pair_type == "PIN-PIN":
                buckets["PIN-PIN"][sev].append((a, b))
            elif pair_type == "IN-PIN":
                buckets["IN-PIN-EXPLICIT"][sev].append((a, b))
            else:
                buckets["IN-IN"][sev].append((a, b))

        # Collect bounded inherited IN-PIN candidates from explicit IN-IN pairs (Rule 2)
        if pair_type == "IN-IN" and len(buckets["IN-PIN-INHERITED"][sev]) < 200:
            for parent_in, other_in in ((a, b), (b, a)):
                pins = ddi_fetcher.get_child_pins(parent_in)
                if not pins:
                    continue
                other_partners = ddi_fetcher.get_interacting_partners(other_in)
                added = False
                for pin in pins:
                    # Only inherit when (other_in, pin) has NO explicit DDI record
                    # skip when some of pin's participant has ddi record
                    if pin in other_partners:
                        continue
                    inh_pair = (min(other_in, pin), max(other_in, pin))
                    if inh_pair in seen_inherited:
                        continue
                    if (
                        exclude_group_keys is not None
                        and frozenset(inh_pair) in exclude_group_keys
                    ):
                        continue
                    if not _satisfies_alias_rule(
                        inh_pair, alias_rxcuis, allow_one_canonical
                    ):
                        continue
                    seen_inherited.add(inh_pair)
                    buckets["IN-PIN-INHERITED"][sev].append(inh_pair)
                    added = True
                    break
                if added:
                    break

    for b in BUCKET_ORDER:
        for sev, _ in SEVERITY_RATIOS:
            rng.shuffle(buckets[b][sev])

    return buckets


def _bucket_quotas(n_items: int) -> dict[str, int]:
    """Compute target pair-type quotas (4% PIN-PIN, 8% explicit IN-PIN, 8% inherited IN-PIN, 80% IN-IN).

    Args:
        n_items: Total number of pairs or pair+distractor groups to sample.

    Returns:
        Dictionary mapping each bucket name in BUCKET_ORDER to its target integer count.
    """
    if n_items < 5:
        return {
            "PIN-PIN": 0,
            "IN-PIN-EXPLICIT": 0,
            "IN-PIN-INHERITED": 0,
            "IN-IN": n_items,
        }
    pin_pin = max(1, round(n_items * 0.04)) if n_items >= 10 else 0
    in_pin_exp = max(1, round(n_items * 0.08))
    in_pin_inh = max(1, round(n_items * 0.08))
    in_in = max(0, n_items - pin_pin - in_pin_exp - in_pin_inh)
    return {
        "PIN-PIN": pin_pin,
        "IN-PIN-EXPLICIT": in_pin_exp,
        "IN-PIN-INHERITED": in_pin_inh,
        "IN-IN": in_in,
    }


def sample_pairs(
    ddi_fetcher: DDIFetcher,
    n_pairs: int,
    *,
    rng: random.Random,
    alias_rxcuis: AbstractSet[str] | None = None,
    allow_one_canonical: bool = False,
    exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
) -> list[RawTopologyGroup]:
    """Sample N = 2 interacting pairs balanced across severities and IN-IN / IN-PIN / PIN-PIN.

    Shared by:
        - Stage 1 (OneInteractionSampler): alias_rxcuis=None
        - Stage 3 (MixedComplexitySampler): alias_rxcuis=..., allow_one_canonical=True
        - Stage 4 (HighLevelSampler): alias_rxcuis=..., allow_one_canonical=False

    Args:
        ddi_fetcher: Stage 2 DDI lookup engine.
        n_pairs: Number of N=2 interacting pairs to sample.
        rng: Deterministic stage random number generator.
        alias_rxcuis: Set of RxCUIs that have at least one non-canonical alias.
            Leave None for Stage 1 (Canonical); pass alias set for Stage 3 & Stage 4.
        allow_one_canonical: Only used when alias_rxcuis is provided.
            - True (Stage 3): allows 1 drug in the pair to lack an alias (it becomes Canonical).
            - False (Stage 4): requires both drugs in the pair to have aliases.
        exclude_group_keys: Optional set of frozenset[str] drug combinations already
            sampled in earlier stages, preventing duplicate drug sets across stages.

    Returns:
        List of RawTopologyGroup objects with topology='pair' (N=2).
    """
    if n_pairs <= 0:
        return []

    severity_quotas = compute_severity_quotas(n_pairs)
    type_targets = _bucket_quotas(n_pairs)
    buckets = _collect_pair_buckets(
        ddi_fetcher,
        rng,
        alias_rxcuis=alias_rxcuis,
        allow_one_canonical=allow_one_canonical,
        exclude_group_keys=exclude_group_keys,
    )

    selected: list[tuple[str, str]] = []
    seen_keys: set[frozenset[str]] = set()
    sev_counts: dict[SeverityLevel, int] = {sev: 0 for sev in severity_quotas}

    def _draw(bucket_name: str, limit: int) -> None:
        drawn = 0
        for sev, target_sev in severity_quotas.items():
            for pair in buckets[bucket_name][sev]:
                if drawn >= limit or len(selected) >= n_pairs:
                    return
                if sev_counts[sev] >= target_sev:
                    break
                key = frozenset(pair)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                selected.append(pair)
                sev_counts[sev] += 1
                drawn += 1

    # 1. Draw target shares for PIN-PIN, explicit IN-PIN, and inherited IN-PIN
    for b_name in ("PIN-PIN", "IN-PIN-EXPLICIT", "IN-PIN-INHERITED"):
        _draw(b_name, type_targets[b_name])

    # 2. Fill remaining severity quotas from IN-IN, spilling over if needed
    for b_name in ("IN-IN", "IN-PIN-EXPLICIT", "IN-PIN-INHERITED", "PIN-PIN"):
        if len(selected) < n_pairs:
            _draw(b_name, n_pairs - len(selected))

    return [
        RawTopologyGroup(
            topology="pair",
            rxcuis=tuple(sorted(pair)),
            interacting_pairs=((min(pair[0], pair[1]), max(pair[0], pair[1])),),
            non_interacting_pairs=(),
        )
        for pair in selected
    ]


def sample_pair_with_distractor(
    ddi_fetcher: DDIFetcher,
    n_groups: int,
    *,
    rng: random.Random,
    alias_rxcuis: AbstractSet[str] | None = None,
    allow_one_canonical: bool = False,
    exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
) -> list[RawTopologyGroup]:
    """Sample N = 3 groups containing 1 interacting pair + 1 verified non-interacting distractor.

    Shared by:
        - Stage 1 (OneInteractionSampler): alias_rxcuis=None
        - Stage 3 (MixedComplexitySampler): alias_rxcuis=..., allow_one_canonical=True
        - Stage 4 (HighLevelSampler): alias_rxcuis=..., allow_one_canonical=False

    Args:
        ddi_fetcher: Stage 2 DDI lookup engine.
        n_groups: Number of N=3 (pair + distractor) groups to sample.
        rng: Deterministic stage random number generator.
        alias_rxcuis: Set of RxCUIs that have at least one non-canonical alias.
            Leave None for Stage 1 (Canonical); pass alias set for Stage 3 & Stage 4.
        allow_one_canonical: Only used when alias_rxcuis is provided.
            - True (Stage 3): at least 2 of the 3 drugs must have aliases (1 becomes Canonical).
            - False (Stage 4): all 3 drugs (the interacting pair + the distractor) must have aliases.
        exclude_group_keys: Optional set of frozenset[str] 3-drug combinations already
            sampled in earlier stages, preventing duplicate drug sets across stages.

    Returns:
        List of RawTopologyGroup objects with topology='one_interaction_multi' (N=3,
        1 interacting pair, 2 verified non-interacting pairs).
    """
    if n_groups <= 0:
        return []

    severity_quotas = compute_severity_quotas(n_groups)
    type_targets = _bucket_quotas(n_groups)
    buckets = _collect_pair_buckets(
        ddi_fetcher,
        rng,
        alias_rxcuis=alias_rxcuis,
        allow_one_canonical=allow_one_canonical,
        exclude_group_keys=None,
    )

    distractor_pool = sorted(ddi_fetcher.ddi_participants)
    if alias_rxcuis is not None and not allow_one_canonical:
        distractor_pool = [r for r in distractor_pool if r in alias_rxcuis]

    selected: list[RawTopologyGroup] = []
    seen_keys: set[frozenset[str]] = set()
    sev_counts: dict[SeverityLevel, int] = {sev: 0 for sev in severity_quotas}

    def _try_expand(pair: tuple[str, str], sev: SeverityLevel) -> bool:
        a, b = pair
        root_a, root_b = ddi_fetcher.root_in(a), ddi_fetcher.root_in(b)
        if root_a == root_b:
            return False

        shuffled_distractors = list(distractor_pool)
        rng.shuffle(shuffled_distractors)

        for d in shuffled_distractors:
            if d in (a, b) or ddi_fetcher.root_in(d) in (root_a, root_b):
                continue
            group = (a, b, d)
            if not _satisfies_alias_rule(group, alias_rxcuis, allow_one_canonical):
                continue
            key = frozenset(group)
            if key in seen_keys or (
                exclude_group_keys is not None and key in exclude_group_keys
            ):
                continue
            # Distractor d must be verified non-interacting with BOTH a and b
            if not (
                ddi_fetcher.is_non_interacting_pair(a, d)
                and ddi_fetcher.is_non_interacting_pair(b, d)
            ):
                continue

            seen_keys.add(key)
            sev_counts[sev] += 1
            non_inter = tuple(sorted([(min(a, d), max(a, d)), (min(b, d), max(b, d))]))
            selected.append(
                RawTopologyGroup(
                    topology="one_interaction_multi",
                    rxcuis=tuple(sorted(group)),
                    interacting_pairs=((min(a, b), max(a, b)),),
                    non_interacting_pairs=non_inter,
                )
            )
            return True
        return False

    def _draw_multi(bucket_name: str, limit: int) -> None:
        drawn = 0
        for sev, target_sev in severity_quotas.items():
            for pair in buckets[bucket_name][sev]:
                if drawn >= limit or len(selected) >= n_groups:
                    return
                if sev_counts[sev] >= target_sev:
                    break
                if _try_expand(pair, sev):
                    drawn += 1

    for b_name in ("PIN-PIN", "IN-PIN-EXPLICIT", "IN-PIN-INHERITED"):
        _draw_multi(b_name, type_targets[b_name])

    for b_name in ("IN-IN", "IN-PIN-EXPLICIT", "IN-PIN-INHERITED", "PIN-PIN"):
        if len(selected) < n_groups:
            _draw_multi(b_name, n_groups - len(selected))

    if len(selected) < n_groups:
        raise RuntimeError(
            f"Failed to sample {n_groups} one_interaction_multi groups (got {len(selected)})."
        )

    return selected


def sample_chains(
    ddi_fetcher: DDIFetcher,
    *,
    n_open: int,
    n_triangle: int,
    rng: random.Random,
    alias_rxcuis: AbstractSet[str] | None = None,
    allow_one_canonical: bool = False,
    exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
) -> list[RawTopologyGroup]:
    """Sample N = 3 open chains (A-B-C, 2 DDIs + 1 non-DDI) and closed triangles (3 DDIs).

    Shared by:
        - Stage 2 (ChainedInteractionSampler): alias_rxcuis=None
        - Stage 3 (MixedComplexitySampler): alias_rxcuis=..., allow_one_canonical=True
        - Stage 4 (HighLevelSampler): alias_rxcuis=..., allow_one_canonical=False

    Args:
        ddi_fetcher: Stage 2 DDI lookup engine.
        n_open: Number of N=3 'open_chain' groups to sample (hub B interacts with A and C;
            A and C are verified non-interacting).
        n_triangle: Number of N=3 'triangle' groups to sample (all 3 pairs A-B, B-C, A-C interact).
        rng: Deterministic stage random number generator.
        alias_rxcuis: Set of RxCUIs that have at least one non-canonical alias.
            Leave None for Stage 2 (Canonical); pass alias set for Stage 3 & Stage 4.
        allow_one_canonical: Only used when alias_rxcuis is provided.
            - True (Stage 3): at least 2 of the 3 drugs in the chain must have aliases.
            - False (Stage 4): all 3 drugs in the chain must have aliases.
        exclude_group_keys: Optional set of frozenset[str] 3-drug combinations already
            sampled in earlier stages, preventing duplicate drug sets across stages.

    Returns:
        List of RawTopologyGroup objects containing n_open 'open_chain' groups followed
        by n_triangle 'triangle' groups.
    """
    selected: list[RawTopologyGroup] = []
    seen_keys: set[frozenset[str]] = set()

    eligible_hubs = [
        r
        for r in sorted(ddi_fetcher.ddi_participants)
        if ddi_fetcher.interaction_count(r) >= 2
        and (alias_rxcuis is None or allow_one_canonical or r in alias_rxcuis)
    ]

    def _collect(
        topology: PairTopology, target_count: int, require_ac_interacts: bool
    ) -> None:
        if target_count <= 0:
            return
        hubs = list(eligible_hubs)
        rng.shuffle(hubs)
        collected = 0

        for b in hubs:
            if collected >= target_count:
                break
            partners = [
                p
                for p in sorted(ddi_fetcher.get_interacting_partners(b))
                if alias_rxcuis is None or allow_one_canonical or p in alias_rxcuis
            ]
            if len(partners) < 2:
                continue
            rng.shuffle(partners)

            root_b = ddi_fetcher.root_in(b)
            found_for_hub = False
            for i in range(len(partners)):
                for j in range(i + 1, len(partners)):
                    a, c = partners[i], partners[j]
                    group = (a, b, c)
                    if not _satisfies_alias_rule(
                        group, alias_rxcuis, allow_one_canonical
                    ):
                        continue
                    key = frozenset(group)
                    if key in seen_keys or (
                        exclude_group_keys is not None and key in exclude_group_keys
                    ):
                        continue
                    if (
                        len({ddi_fetcher.root_in(a), root_b, ddi_fetcher.root_in(c)})
                        != 3
                    ):
                        continue

                    if require_ac_interacts:
                        # Closed triangle: (a, c) must also interact
                        if not ddi_fetcher.get_ddi(a, c):
                            continue
                        inter = tuple(
                            sorted(
                                [
                                    (min(a, b), max(a, b)),
                                    (min(b, c), max(b, c)),
                                    (min(a, c), max(a, c)),
                                ]
                            )
                        )
                        non_inter: tuple[tuple[str, str], ...] = ()
                    else:
                        # Open chain: (a, c) must be verified non-interacting
                        if not ddi_fetcher.is_non_interacting_pair(a, c):
                            continue
                        inter = tuple(
                            sorted([(min(a, b), max(a, b)), (min(b, c), max(b, c))])
                        )
                        non_inter = ((min(a, c), max(a, c)),)

                    seen_keys.add(key)
                    selected.append(
                        RawTopologyGroup(
                            topology=topology,
                            rxcuis=tuple(sorted(group)),
                            interacting_pairs=inter,
                            non_interacting_pairs=non_inter,
                        )
                    )
                    collected += 1
                    found_for_hub = True
                    break
                if found_for_hub:
                    break

        if collected < target_count:
            raise RuntimeError(
                f"Failed to sample {target_count} {topology} groups (got {collected})."
            )

    _collect("open_chain", n_open, require_ac_interacts=False)
    _collect("triangle", n_triangle, require_ac_interacts=True)
    return selected
