from __future__ import annotations

import random
import time

from evaluation_ddi_rag.fetchers.negative import NegativeDDIFetcher
from evaluation_ddi_rag.fetchers.positive import PositiveDDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer


def test_positive_fetcher_in_pin_interaction(pos_fetcher: PositiveDDIFetcher) -> None:
    """Verify pos_builder.get_ddi('16681', '1000112') returns the IN–PIN

    interaction between acarbose (IN) and medroxyprogesterone acetate (PIN).
    """
    ddi_facts = pos_fetcher.get_ddi("16681", "1000112")
    assert len(ddi_facts) > 0
    severities = [f.severity for f in ddi_facts]
    assert "Moderate" in severities
    assert pos_fetcher.get_pair_type("16681", "1000112") == "IN-PIN"


def test_positive_fetcher_parent_in_resolution(pos_fetcher: PositiveDDIFetcher) -> None:
    """Verify pos_builder.get_ddi resolves omeprazole magnesium / Prilosec (PIN/Brand)

    + warfarin (IN: 11289) via parent IN omeprazole (7646).
    """
    # 203345: Prilosec brand CUI; 236486: omeprazole magnesium PIN CUI
    for cui in ("203345", "236486"):
        ddi_facts = pos_fetcher.get_ddi(cui, "11289")
        assert len(ddi_facts) > 0, f"Expected interaction for cui {cui} with 11289"
        severities = [f.severity for f in ddi_facts]
        assert "Moderate" in severities


def test_negative_fetcher_same_root_rejection(neg_fetcher: NegativeDDIFetcher) -> None:
    """Verify neg_builder.is_negative_pair rejects pairing same root IN drugs

    (e.g., omeprazole 7646 vs omeprazole magnesium 236486 / Prilosec 203345).
    """
    for cui in ("203345", "236486"):
        assert not neg_fetcher.is_negative_pair("7646", cui)
        assert not neg_fetcher.is_negative_pair(cui, "7646")


def test_negative_fetcher_family_member_rejection(neg_fetcher: NegativeDDIFetcher) -> None:
    """Verify neg_builder.is_negative_pair rejects pairs where an IN/PIN family member

    interacts (e.g., omeprazole magnesium / Prilosec vs warfarin).
    """
    for cui in ("203345", "236486"):
        assert not neg_fetcher.is_negative_pair(cui, "11289")
        assert not neg_fetcher.is_negative_pair("11289", cui)


def test_negative_fetcher_unknown_severity_rejection(neg_fetcher: NegativeDDIFetcher) -> None:
    """Verify neg_builder.is_negative_pair('161', '7646') (acetaminophen vs.

    omeprazole, which has 'Unknown' severity in DDInter) is False ('Unknown' never treated as negative).
    """
    assert not neg_fetcher.is_negative_pair("161", "7646")
    assert not neg_fetcher.is_negative_pair("7646", "161")


def test_negative_fetcher_sampling_performance_and_correctness(neg_fetcher: NegativeDDIFetcher) -> None:
    """Verify 100% of pairs and triplets returned by sample_shared_partner_negative_pairs

    and sample_safe_triplets pass is_negative_pair in < 1 second.
    """
    rng = random.Random(42)

    # 1. Shared-partner hard negative pairs
    t0 = time.perf_counter()
    pairs = neg_fetcher.sample_shared_partner_negative_pairs(
        count=100, rng=rng, require_rich_surface=True
    )
    t1 = time.perf_counter()
    assert len(pairs) == 100
    assert (t1 - t0) < 1.0, f"Shared-partner sampling took {t1 - t0:.4f}s, expected < 1s"
    for rxcui_a, rxcui_b in pairs:
        assert neg_fetcher.is_negative_pair(rxcui_a, rxcui_b)
        assert rxcui_a != rxcui_b

    # 2. Safe triplets
    t0 = time.perf_counter()
    triplets = neg_fetcher.sample_safe_triplets(count=100, rng=rng, require_rich_surface=True)
    t1 = time.perf_counter()
    assert len(triplets) == 100
    assert (t1 - t0) < 1.0, f"Triplet sampling took {t1 - t0:.4f}s, expected < 1s"
    for rxcui_a, rxcui_b, rxcui_c in triplets:
        assert neg_fetcher.is_negative_pair(rxcui_a, rxcui_b)
        assert neg_fetcher.is_negative_pair(rxcui_b, rxcui_c)
        assert neg_fetcher.is_negative_pair(rxcui_a, rxcui_c)
        assert len({rxcui_a, rxcui_b, rxcui_c}) == 3


def test_no_upward_pin_to_in_projection_in_positive_fetcher(
    pos_fetcher: PositiveDDIFetcher,
) -> None:
    """Verify PositiveDDIFetcher enforces strict PIN ground truth with zero upward projection."""
    # 1. projected_root_ddi_pairs removed from PositiveDDIFetcher
    assert not hasattr(pos_fetcher, "projected_root_ddi_pairs")

    # 2. ado-trastuzumab emtansine (PIN: 1371041) interacts with paroxetine (IN: 32937),
    # but parent IN trastuzumab (224905) has ZERO interaction with paroxetine in DDInter 2.0
    pin_facts = pos_fetcher.get_ddi("1371041", "32937")
    assert len(pin_facts) > 0
    in_facts = pos_fetcher.get_ddi("224905", "32937")
    assert in_facts == []

    # 3. isosorbide mononitrate (PIN: 28004) interacts with ibuprofen (IN: 5640),
    # but parent IN isosorbide (6057) has ZERO interaction with ibuprofen
    pin_facts2 = pos_fetcher.get_ddi("28004", "5640")
    assert len(pin_facts2) > 0
    in_facts2 = pos_fetcher.get_ddi("6057", "5640")
    assert in_facts2 == []

    # 4. acarbose (IN: 16681) interacts with medroxyprogesterone acetate (PIN: 1000112),
    # but base IN medroxyprogesterone (6691) has ZERO interaction with acarbose
    pin_facts3 = pos_fetcher.get_ddi("16681", "1000112")
    assert len(pin_facts3) > 0
    in_facts3 = pos_fetcher.get_ddi("16681", "6691")
    assert in_facts3 == []


def test_negative_fetcher_subtracts_potential_positive_ins(
    pos_fetcher: PositiveDDIFetcher, neg_fetcher: NegativeDDIFetcher
) -> None:
    """Verify NegativeDDIFetcher subtracts potential-positive IN pairs into the Exclusion Zone."""
    # 1. Potential-positive IN pairs sit in the Exclusion Zone:
    # get_ddi == [] (not positive) AND is_negative_pair == False (not negative)!
    assert pos_fetcher.get_ddi("224905", "32937") == []
    assert not neg_fetcher.is_negative_pair("224905", "32937")

    assert pos_fetcher.get_ddi("6057", "5640") == []
    assert not neg_fetcher.is_negative_pair("6057", "5640")

    assert pos_fetcher.get_ddi("16681", "6691") == []
    assert not neg_fetcher.is_negative_pair("16681", "6691")

    # 2. Sibling PIN shadow is also excluded from negatives
    # trastuzumab deruxtecan (PIN: 2267582) vs paroxetine (IN: 32937)
    assert pos_fetcher.get_ddi("2267582", "32937") == []
    assert not neg_fetcher.is_negative_pair("2267582", "32937")

    # 3. Downward potential-positive exclusion:
    # hydrocortisone (5492) interacts with temazepam (10355).
    # hydrocortisone butyrate (PIN: 103468) does NOT have an interaction with temazepam in DDInter,
    # so it must be excluded from negatives rather than marked guaranteed safe.
    assert len(pos_fetcher.get_ddi("5492", "10355")) > 0
    assert pos_fetcher.get_ddi("103468", "10355") == []
    assert not neg_fetcher.is_negative_pair("103468", "10355")

    # 4. Verify potential_positive_parent_ins structure
    assert len(neg_fetcher.potential_positive_parent_ins) == 50
    active_parents = {"5492", "224905", "8703", "1552337", "6057", "1797118"}
    assert active_parents.issubset(neg_fetcher.potential_positive_parent_ins)

    # 5. Verify Strategy N2 (exclude_potential_positive_ins=True)
    neg_fetcher_n2 = NegativeDDIFetcher.from_positive_fetcher(
        pos_fetcher, exclude_potential_positive_ins=True
    )
    for p_in in active_parents:
        assert p_in not in neg_fetcher_n2.candidate_pool
        # Substance-level rejection in is_negative_pair
        assert not neg_fetcher_n2.is_negative_pair(p_in, "161")


def test_active_pin_no_downward_parent_in_leakage(
    pos_fetcher: PositiveDDIFetcher,
) -> None:
    """Verify participating PIN substances are isolated from downward parent IN interaction leakage."""
    # hydrocortisone (5492) interacts with temazepam (10355), but hydrocortisone butyrate (103468) does not
    assert len(pos_fetcher.get_ddi("5492", "10355")) > 0
    assert pos_fetcher.get_ddi("103468", "10355") == []

    # hydrocortisone (5492) has Major interaction with ciprofloxacin (2551),
    # but hydrocortisone butyrate (103468) retains its exact Unknown severity (not overwritten)
    pin_cipro = pos_fetcher.get_ddi("103468", "2551")
    assert {f.severity for f in pin_cipro} == {"Unknown"}
    par_cipro = pos_fetcher.get_ddi("5492", "2551")
    assert {f.severity for f in par_cipro} == {"Major"}

    # Warfarin interacts with ado-trastuzumab emtansine with severity Major,
    # whereas warfarin interacts with parent trastuzumab with severity Moderate.
    pin_facts = pos_fetcher.get_ddi("1371041", "11289")
    assert any(f.severity == "Major" for f in pin_facts)

    parent_facts = pos_fetcher.get_ddi("224905", "11289")
    assert any(f.severity == "Moderate" for f in parent_facts)
    assert all(f.severity != "Major" for f in parent_facts)


def test_surface_profile_canonical_name_and_pin_isolation(
    pos_fetcher: PositiveDDIFetcher,
) -> None:
    """Verify canonical_name bug fix and surface form isolation between parent IN and participating PIN."""
    # 1. canonical_name contains drug name, not tty string ('IN' / 'PIN')
    prof_warfarin = pos_fetcher.get_surface_profile("11289")
    assert prof_warfarin.canonical_name == "warfarin"
    assert prof_warfarin.tty == "IN"

    prof_pin = pos_fetcher.get_surface_profile("1371041")
    assert prof_pin.canonical_name == "ado-trastuzumab emtansine"
    assert prof_pin.tty == "PIN"

    # 2. PIN brand isolation: PIN 2468230 (Pfizer BNT162b2) must NOT inherit Moderna's Mnexspike from parent IN
    prof_bnt = pos_fetcher.get_surface_profile("2468230")
    for b in prof_bnt.brands:
        assert "Mnexspike" not in b

    # 3. Parent IN alias isolation: trastuzumab (224905) must NOT list participating PINs as precise_ingredients
    prof_trastuzumab = pos_fetcher.get_surface_profile("224905")
    lower_pins = [p.lower() for p in prof_trastuzumab.precise_ingredients]
    assert "ado-trastuzumab emtansine" not in lower_pins
    assert "trastuzumab deruxtecan" not in lower_pins

    # 4. Non-participating salt PINs (e.g. omeprazole magnesium for omeprazole 7646) remain valid surface forms
    prof_omeprazole = pos_fetcher.get_surface_profile("7646")
    lower_om_pins = [p.lower() for p in prof_omeprazole.precise_ingredients]
    assert "omeprazole magnesium" in lower_om_pins


def test_negative_fetcher_pool_separation_and_counts(
    knowledge_buffer: KnowledgeBuffer,
    pos_fetcher: PositiveDDIFetcher,
    neg_fetcher: NegativeDDIFetcher,
) -> None:
    """Verify strict separation, disjointness, and counts of Negative Participant and Pure Negative pools."""
    # 1. Category 1: Negative Participant pool
    assert len(neg_fetcher.candidate_pool) == 1_606
    assert set(neg_fetcher.candidate_pool) == pos_fetcher.ddi_participants

    # 2. Category 2: Pure Negative pool
    assert len(neg_fetcher.pure_negative_pool) == 16_771
    expected_pure = knowledge_buffer.substance_loader - pos_fetcher.ddi_participants
    assert set(neg_fetcher.pure_negative_pool) == expected_pure

    # 3. Strict disjointness invariant: candidate_pool ∩ pure_negative_pool = ∅
    assert set(neg_fetcher.candidate_pool).isdisjoint(set(neg_fetcher.pure_negative_pool))

    # 4. Deterministic ordering: pure_negative_pool is sorted canonically by RxCUI
    assert neg_fetcher.pure_negative_pool == tuple(sorted(neg_fetcher.pure_negative_pool))

    # 5. Strategy N2 (exclude_potential_positive_ins=True)
    neg_fetcher_n2 = NegativeDDIFetcher.from_positive_fetcher(
        pos_fetcher, exclude_potential_positive_ins=True
    )
    assert len(neg_fetcher_n2.candidate_pool) == 1_600  # -6 active parent INs
    assert len(neg_fetcher_n2.pure_negative_pool) == 16_727  # -44 non-active parent INs
    assert set(neg_fetcher_n2.candidate_pool).isdisjoint(set(neg_fetcher_n2.pure_negative_pool))


def test_sample_pure_negative_pairs_correctness_and_performance(
    pos_fetcher: PositiveDDIFetcher,
    neg_fetcher: NegativeDDIFetcher,
) -> None:
    """Verify sample_pure_negative_pairs draws exclusively from pure_negative_pool in < 1 second."""
    rng = random.Random(42)
    pure_set = set(neg_fetcher.pure_negative_pool)
    participant_set = pos_fetcher.ddi_participants

    t0 = time.perf_counter()
    pairs = neg_fetcher.sample_pure_negative_pairs(
        count=100, rng=rng, require_rich_surface=True
    )
    t1 = time.perf_counter()

    assert len(pairs) == 100
    assert (t1 - t0) < 1.0, f"Pure negative pair sampling took {t1 - t0:.4f}s, expected < 1s"

    for rxcui_a, rxcui_b in pairs:
        # Strictly from Category 2 pool
        assert rxcui_a in pure_set and rxcui_b in pure_set
        assert rxcui_a not in participant_set and rxcui_b not in participant_set
        assert rxcui_a != rxcui_b

        # Must satisfy all exclusion rules
        assert neg_fetcher.is_negative_pair(rxcui_a, rxcui_b)
        assert pos_fetcher.get_ddi(rxcui_a, rxcui_b) == []

        # Rich surface requirement
        prof_a = pos_fetcher.get_surface_profile(rxcui_a)
        prof_b = pos_fetcher.get_surface_profile(rxcui_b)
        assert prof_a.has_non_canonical and prof_b.has_non_canonical

    # Determinism check: same seed produces identical pairs
    rng2 = random.Random(42)
    pairs2 = neg_fetcher.sample_pure_negative_pairs(
        count=100, rng=rng2, require_rich_surface=True
    )
    assert pairs == pairs2


def test_sample_pure_negative_triplets_correctness_and_performance(
    pos_fetcher: PositiveDDIFetcher,
    neg_fetcher: NegativeDDIFetcher,
) -> None:
    """Verify sample_pure_negative_triplets draws exclusively from pure_negative_pool in < 1 second."""
    rng = random.Random(42)
    pure_set = set(neg_fetcher.pure_negative_pool)
    participant_set = pos_fetcher.ddi_participants

    t0 = time.perf_counter()
    triplets = neg_fetcher.sample_pure_negative_triplets(
        count=100, rng=rng, require_rich_surface=True
    )
    t1 = time.perf_counter()

    assert len(triplets) == 100
    assert (t1 - t0) < 1.0, f"Pure negative triplet sampling took {t1 - t0:.4f}s, expected < 1s"

    for rxcui_a, rxcui_b, rxcui_c in triplets:
        # Strictly from Category 2 pool
        assert rxcui_a in pure_set and rxcui_b in pure_set and rxcui_c in pure_set
        assert (
            rxcui_a not in participant_set
            and rxcui_b not in participant_set
            and rxcui_c not in participant_set
        )
        assert len({rxcui_a, rxcui_b, rxcui_c}) == 3

        # All pairwise combinations must satisfy is_negative_pair
        assert neg_fetcher.is_negative_pair(rxcui_a, rxcui_b)
        assert neg_fetcher.is_negative_pair(rxcui_b, rxcui_c)
        assert neg_fetcher.is_negative_pair(rxcui_a, rxcui_c)

        # Rich surface requirement
        for rxcui in (rxcui_a, rxcui_b, rxcui_c):
            assert pos_fetcher.get_surface_profile(rxcui).has_non_canonical

    # Determinism check
    rng2 = random.Random(42)
    triplets2 = neg_fetcher.sample_pure_negative_triplets(
        count=100, rng=rng2, require_rich_surface=True
    )
    assert triplets == triplets2


def test_negative_participant_samplers_stay_in_participant_pool(
    pos_fetcher: PositiveDDIFetcher,
    neg_fetcher: NegativeDDIFetcher,
) -> None:
    """Verify Category 1 samplers draw strictly from ddi_participants."""
    rng = random.Random(42)
    participant_set = pos_fetcher.ddi_participants
    pure_set = set(neg_fetcher.pure_negative_pool)

    # 1. Shared-partner hard negative pairs
    pairs = neg_fetcher.sample_shared_partner_negative_pairs(
        count=50, rng=rng, require_rich_surface=True
    )
    for rxcui_a, rxcui_b in pairs:
        assert rxcui_a in participant_set and rxcui_b in participant_set
        assert rxcui_a not in pure_set and rxcui_b not in pure_set

    # 2. Safe triplets
    triplets = neg_fetcher.sample_safe_triplets(
        count=50, rng=rng, require_rich_surface=True
    )
    for rxcui_a, rxcui_b, rxcui_c in triplets:
        assert (
            rxcui_a in participant_set
            and rxcui_b in participant_set
            and rxcui_c in participant_set
        )
        assert (
            rxcui_a not in pure_set
            and rxcui_b not in pure_set
            and rxcui_c not in pure_set
        )


def test_fetcher_lookup_table_api_and_no_graph_aliases(
    pos_fetcher: PositiveDDIFetcher,
    neg_fetcher: NegativeDDIFetcher,
) -> None:
    """Verify lookup-table API methods and ensure legacy graph-analogy symbols are removed."""
    # PositiveDDIFetcher lookup-table methods
    all_pairs = pos_fetcher.iter_ddi_pairs(require_rich_surface=False)
    assert len(all_pairs) == 133_455

    rich_pairs = pos_fetcher.iter_ddi_pairs(require_rich_surface=True)
    assert 0 < len(rich_pairs) <= len(all_pairs)

    warfarin_partners = pos_fetcher.get_interacting_partners("11289")
    assert len(warfarin_partners) > 0
    assert pos_fetcher.interaction_count("11289") == len(warfarin_partners)
    assert "7646" in warfarin_partners  # omeprazole
    assert pos_fetcher.partner_lookup["11289"] == warfarin_partners

    # Legacy graph attributes/methods removed from PositiveDDIFetcher
    for legacy_attr in ("adj", "active_ddi_nodes", "iter_edges", "neighbors", "degree"):
        assert not hasattr(pos_fetcher, legacy_attr), f"Unexpected graph symbol: {legacy_attr}"

    # Legacy graph attributes/methods removed from NegativeDDIFetcher
    for legacy_attr in (
        "exclude_potential_positive_in_nodes",
        "sample_hard_negative_2hop_pairs",
    ):
        assert not hasattr(neg_fetcher, legacy_attr), f"Unexpected graph symbol: {legacy_attr}"
