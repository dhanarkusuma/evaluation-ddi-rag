from __future__ import annotations

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer


def test_in_pin_interaction(ddi_fetcher: DDIFetcher) -> None:
    """Verify ddi_fetcher.get_ddi('16681', '1000112') returns the IN–PIN
    interaction between acarbose (IN) and medroxyprogesterone acetate (PIN).
    """
    ddi_facts = ddi_fetcher.get_ddi("16681", "1000112")
    assert len(ddi_facts) > 0
    severities = [f.severity for f in ddi_facts]
    assert "Moderate" in severities
    assert ddi_fetcher.get_pair_type("16681", "1000112") == "IN-PIN"


def test_parent_in_resolution(ddi_fetcher: DDIFetcher) -> None:
    """Verify ddi_fetcher.get_ddi resolves omeprazole magnesium / Prilosec (PIN/Brand)
    + warfarin (IN: 11289) via parent IN omeprazole (7646).
    """
    # 203345: Prilosec brand CUI; 236486: omeprazole magnesium PIN CUI
    for cui in ("203345", "236486"):
        ddi_facts = ddi_fetcher.get_ddi(cui, "11289")
        assert len(ddi_facts) > 0, f"Expected interaction for cui {cui} with 11289"
        severities = [f.severity for f in ddi_facts]
        assert "Moderate" in severities


def test_same_root_rejection(ddi_fetcher: DDIFetcher) -> None:
    """Verify ddi_fetcher.is_non_interacting_pair rejects pairing same root IN drugs
    (e.g., omeprazole 7646 vs omeprazole magnesium 236486 / Prilosec 203345).
    """
    for cui in ("203345", "236486"):
        assert not ddi_fetcher.is_non_interacting_pair("7646", cui)
        assert not ddi_fetcher.is_non_interacting_pair(cui, "7646")


def test_family_member_rejection(ddi_fetcher: DDIFetcher) -> None:
    """Verify ddi_fetcher.is_non_interacting_pair rejects pairs where an IN/PIN family member
    interacts (e.g., omeprazole magnesium / Prilosec vs warfarin).
    """
    for cui in ("203345", "236486"):
        assert not ddi_fetcher.is_non_interacting_pair(cui, "11289")
        assert not ddi_fetcher.is_non_interacting_pair("11289", cui)


def test_unknown_severity_rejection(ddi_fetcher: DDIFetcher) -> None:
    """Verify ddi_fetcher.is_non_interacting_pair('161', '7646') (acetaminophen vs.
    omeprazole, which has 'Unknown' severity in DDInter) is False ('Unknown' never treated as non-interacting).
    """
    assert not ddi_fetcher.is_non_interacting_pair("161", "7646")
    assert not ddi_fetcher.is_non_interacting_pair("7646", "161")


def test_no_upward_pin_to_in_projection_in_fetcher(
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify DDIFetcher enforces strict PIN ground truth with zero upward projection."""
    # 1. projected_root_ddi_pairs removed from DDIFetcher
    assert not hasattr(ddi_fetcher, "projected_root_ddi_pairs")

    # 2. ado-trastuzumab emtansine (PIN: 1371041) interacts with paroxetine (IN: 32937),
    # but parent IN trastuzumab (224905) has ZERO interaction with paroxetine in DDInter 2.0
    pin_facts = ddi_fetcher.get_ddi("1371041", "32937")
    assert len(pin_facts) > 0
    in_facts = ddi_fetcher.get_ddi("224905", "32937")
    assert in_facts == []

    # 3. isosorbide mononitrate (PIN: 28004) interacts with ibuprofen (IN: 5640),
    # but parent IN isosorbide (6057) has ZERO interaction with ibuprofen
    pin_facts2 = ddi_fetcher.get_ddi("28004", "5640")
    assert len(pin_facts2) > 0
    in_facts2 = ddi_fetcher.get_ddi("6057", "5640")
    assert in_facts2 == []

    # 4. acarbose (IN: 16681) interacts with medroxyprogesterone acetate (PIN: 1000112),
    # but base IN medroxyprogesterone (6691) has ZERO interaction with acarbose
    pin_facts3 = ddi_fetcher.get_ddi("16681", "1000112")
    assert len(pin_facts3) > 0
    in_facts3 = ddi_fetcher.get_ddi("16681", "6691")
    assert in_facts3 == []


def test_non_interacting_pair_exclusion_zones_and_strategy_n2(
    knowledge_buffer: KnowledgeBuffer,
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify DDIFetcher subtracts potential-positive IN pairs into the Exclusion Zone."""
    # 1. Potential-positive IN pairs sit in the Exclusion Zone:
    # get_ddi == [] (not positive) AND is_non_interacting_pair == False (not non-interacting)!
    assert ddi_fetcher.get_ddi("224905", "32937") == []
    assert not ddi_fetcher.is_non_interacting_pair("224905", "32937")

    assert ddi_fetcher.get_ddi("6057", "5640") == []
    assert not ddi_fetcher.is_non_interacting_pair("6057", "5640")

    assert ddi_fetcher.get_ddi("16681", "6691") == []
    assert not ddi_fetcher.is_non_interacting_pair("16681", "6691")

    # 2. Sibling PIN shadow (where parent IN has no interaction) is also excluded from non-interacting
    # trastuzumab deruxtecan (PIN: 2267582) vs paroxetine (IN: 32937)
    assert ddi_fetcher.get_ddi("2267582", "32937") == []
    assert not ddi_fetcher.is_non_interacting_pair("2267582", "32937")

    # 3. Downward IN -> PIN inheritance:
    # hydrocortisone (5492) interacts with temazepam (10355).
    # hydrocortisone butyrate (PIN: 103468) has no explicit record with temazepam,
    # so it inherits the parent IN relationship and is rejected as non-interacting.
    parent_temazepam = ddi_fetcher.get_ddi("5492", "10355")
    assert len(parent_temazepam) > 0
    assert ddi_fetcher.get_ddi("103468", "10355") == parent_temazepam
    assert not ddi_fetcher.is_non_interacting_pair("103468", "10355")

    # 4. Verify potential_positive_parent_ins structure
    assert len(ddi_fetcher.potential_positive_parent_ins) == 50
    active_parents = {"5492", "224905", "8703", "1552337", "6057", "1797118"}
    assert active_parents.issubset(ddi_fetcher.potential_positive_parent_ins)

    # 5. Verify Strategy N2 (exclude_potential_positive_ins=True)
    fetcher_n2 = DDIFetcher.from_buffer(
        knowledge_buffer, exclude_potential_positive_ins=True
    )
    for p_in in active_parents:
        assert p_in not in fetcher_n2.get_participant_substances()
        # Substance-level rejection in is_non_interacting_pair
        assert not fetcher_n2.is_non_interacting_pair(p_in, "161")


def test_in_pin_explicit_precedence_and_fallback_inheritance(
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify Rule 1 (explicit PIN precedence) and Rule 2 (IN -> PIN fallback inheritance)."""
    # Rule 1: hydrocortisone (5492) has Major interaction with ciprofloxacin (2551),
    # while hydrocortisone butyrate (103468) has explicit Unknown severity (never overwritten).
    pin_cipro = ddi_fetcher.get_ddi("103468", "2551")
    assert {f.severity for f in pin_cipro} == {"Unknown"}
    par_cipro = ddi_fetcher.get_ddi("5492", "2551")
    assert {f.severity for f in par_cipro} == {"Major"}

    # Rule 1: Warfarin (11289) interacts with ado-trastuzumab emtansine (1371041) with Major,
    # whereas warfarin interacts with parent trastuzumab (224905) with Moderate.
    pin_facts = ddi_fetcher.get_ddi("1371041", "11289")
    assert any(f.severity == "Major" for f in pin_facts)
    parent_facts = ddi_fetcher.get_ddi("224905", "11289")
    assert any(f.severity == "Moderate" for f in parent_facts)
    assert all(f.severity != "Major" for f in parent_facts)

    # Rule 2 (Active PIN fallback): hydrocortisone (5492) interacts with temazepam (10355),
    # while active PIN hydrocortisone butyrate (103468) has no explicit record with temazepam
    # and therefore inherits (5492, 10355) with identical source & severity.
    assert ddi_fetcher.get_ddi("103468", "10355") == ddi_fetcher.get_ddi(
        "5492", "10355"
    )
    assert ddi_fetcher.get_ddi("10355", "103468") == ddi_fetcher.get_ddi(
        "5492", "10355"
    )

    # Rule 2 (Sibling PIN mixed case: (X, Z) and (X, Z1) explicit, (X, Z2) inherited):
    # Z = hydrocortisone (5492), X = ciprofloxacin (2551) -> Major
    # Z1 = hydrocortisone butyrate (103468) -> explicit Unknown preserved
    # Z2 = hydrocortisone cypionate (163524) -> no explicit record, inherits Major from (5492, 2551)
    sib_cipro = ddi_fetcher.get_ddi("163524", "2551")
    assert sib_cipro == par_cipro
    assert {f.severity for f in sib_cipro} == {"Major"}


def test_fetcher_substance_pools_and_separation(
    knowledge_buffer: KnowledgeBuffer,
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify strict separation, disjointness, and counts of participant and non-participant substances."""
    # 1. Participant pool
    assert len(ddi_fetcher.ddi_participants) == 1_606
    assert len(ddi_fetcher.get_participant_substances()) == 1_606

    # 2. Non-participant pool
    non_participants = ddi_fetcher.get_non_participant_substances()
    assert len(non_participants) == 16_771
    expected_non_participants = (
        knowledge_buffer.substance_loader - ddi_fetcher.ddi_participants
    )
    assert non_participants == expected_non_participants

    # 3. Strict disjointness invariant: participant ∩ non_participant = ∅
    assert ddi_fetcher.ddi_participants.isdisjoint(non_participants)

    # 4. Strategy N2 (exclude_potential_positive_ins=True)
    fetcher_n2 = DDIFetcher.from_buffer(
        knowledge_buffer, exclude_potential_positive_ins=True
    )
    assert len(fetcher_n2.get_participant_substances()) == 1_600  # -6 active parent INs
    assert (
        len(fetcher_n2.get_non_participant_substances()) == 16_727
    )  # -44 non-active parent INs
    assert fetcher_n2.get_participant_substances().isdisjoint(
        fetcher_n2.get_non_participant_substances()
    )

    # 5. Legacy negative sampling properties and aliases removed
    assert not hasattr(ddi_fetcher, "candidate_pool")
    assert not hasattr(ddi_fetcher, "pure_negative_pool")
    assert not hasattr(ddi_fetcher, "is_negative_pair")


def test_fetcher_lookup_table_api_and_no_graph_aliases(
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify lookup-table API methods, immutability, and ensure legacy graph-analogy symbols are removed."""
    all_pairs = ddi_fetcher.iter_ddi_pairs()
    assert len(all_pairs) == 133_455

    warfarin_partners = ddi_fetcher.get_interacting_partners("11289")
    assert isinstance(warfarin_partners, frozenset)
    assert len(warfarin_partners) > 0
    assert ddi_fetcher.interaction_count("11289") == len(warfarin_partners)
    assert "7646" in warfarin_partners  # omeprazole
    assert ddi_fetcher.partner_lookup["11289"] == warfarin_partners

    # Child PIN helper
    omeprazole_pins = ddi_fetcher.get_child_pins("7646")
    assert "236486" in omeprazole_pins  # omeprazole magnesium

    # Vocabulary and participant helpers
    assert ddi_fetcher.is_in_vocabulary("11289")
    assert ddi_fetcher.is_ddi_participant("11289")
    assert ddi_fetcher.is_in_vocabulary("236486")  # omeprazole magnesium in vocab
    assert not ddi_fetcher.is_ddi_participant(
        "236486"
    )  # but not an explicit DDInter participant
    assert "236486" in ddi_fetcher.get_non_participant_substances()

    # Compact pin_projected_root_pairs (3,925 pairs replacing 133,235)
    assert len(ddi_fetcher.pin_projected_root_pairs) == 3_925
    assert not hasattr(ddi_fetcher, "potential_positive_root_pairs")

    # REF decoupling: DDIFetcher has zero surface profile attributes
    assert not hasattr(ddi_fetcher, "surface_profiles")
    assert not hasattr(ddi_fetcher, "get_surface_profile")

    # Legacy graph attributes/methods removed from DDIFetcher
    for legacy_attr in (
        "adj",
        "active_ddi_nodes",
        "iter_edges",
        "neighbors",
        "degree",
        "exclude_potential_positive_in_nodes",
        "sample_hard_negative_2hop_pairs",
    ):
        assert not hasattr(ddi_fetcher, legacy_attr), (
            f"Unexpected graph symbol: {legacy_attr}"
        )
