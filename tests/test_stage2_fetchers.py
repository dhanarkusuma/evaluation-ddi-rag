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
        # Also verify backward-compatible alias
        assert not ddi_fetcher.is_negative_pair("7646", cui)
        assert not ddi_fetcher.is_negative_pair(cui, "7646")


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

    # 2. Sibling PIN shadow is also excluded from non-interacting
    # trastuzumab deruxtecan (PIN: 2267582) vs paroxetine (IN: 32937)
    assert ddi_fetcher.get_ddi("2267582", "32937") == []
    assert not ddi_fetcher.is_non_interacting_pair("2267582", "32937")

    # 3. Downward potential-positive exclusion:
    # hydrocortisone (5492) interacts with temazepam (10355).
    # hydrocortisone butyrate (PIN: 103468) does NOT have an interaction with temazepam in DDInter,
    # so it must be excluded from non-interacting pairs rather than marked guaranteed safe.
    assert len(ddi_fetcher.get_ddi("5492", "10355")) > 0
    assert ddi_fetcher.get_ddi("103468", "10355") == []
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
        assert p_in not in fetcher_n2.candidate_pool
        # Substance-level rejection in is_non_interacting_pair
        assert not fetcher_n2.is_non_interacting_pair(p_in, "161")


def test_active_pin_no_downward_parent_in_leakage(
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify participating PIN substances are isolated from downward parent IN interaction leakage."""
    # hydrocortisone (5492) interacts with temazepam (10355), but hydrocortisone butyrate (103468) does not
    assert len(ddi_fetcher.get_ddi("5492", "10355")) > 0
    assert ddi_fetcher.get_ddi("103468", "10355") == []

    # hydrocortisone (5492) has Major interaction with ciprofloxacin (2551),
    # but hydrocortisone butyrate (103468) retains its exact Unknown severity (not overwritten)
    pin_cipro = ddi_fetcher.get_ddi("103468", "2551")
    assert {f.severity for f in pin_cipro} == {"Unknown"}
    par_cipro = ddi_fetcher.get_ddi("5492", "2551")
    assert {f.severity for f in par_cipro} == {"Major"}

    # Warfarin interacts with ado-trastuzumab emtansine with severity Major,
    # whereas warfarin interacts with parent trastuzumab with severity Moderate.
    pin_facts = ddi_fetcher.get_ddi("1371041", "11289")
    assert any(f.severity == "Major" for f in pin_facts)

    parent_facts = ddi_fetcher.get_ddi("224905", "11289")
    assert any(f.severity == "Moderate" for f in parent_facts)
    assert all(f.severity != "Major" for f in parent_facts)


def test_surface_profile_canonical_name_and_pin_isolation(
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify canonical_name bug fix and surface form isolation between parent IN and participating PIN."""
    # 1. canonical_name contains drug name, not tty string ('IN' / 'PIN')
    prof_warfarin = ddi_fetcher.get_surface_profile("11289")
    assert prof_warfarin.canonical_name == "warfarin"
    assert prof_warfarin.tty == "IN"

    prof_pin = ddi_fetcher.get_surface_profile("1371041")
    assert prof_pin.canonical_name == "ado-trastuzumab emtansine"
    assert prof_pin.tty == "PIN"

    # 2. PIN brand isolation: PIN 2468230 (Pfizer BNT162b2) must NOT inherit Moderna's Mnexspike from parent IN
    prof_bnt = ddi_fetcher.get_surface_profile("2468230")
    for b in prof_bnt.brands:
        assert "Mnexspike" not in b

    # 3. Parent IN alias isolation: trastuzumab (224905) must NOT list participating PINs as precise_ingredients
    prof_trastuzumab = ddi_fetcher.get_surface_profile("224905")
    lower_pins = [p.lower() for p in prof_trastuzumab.precise_ingredients]
    assert "ado-trastuzumab emtansine" not in lower_pins
    assert "trastuzumab deruxtecan" not in lower_pins

    # 4. Non-participating salt PINs (e.g. omeprazole magnesium for omeprazole 7646) remain valid surface forms
    prof_omeprazole = ddi_fetcher.get_surface_profile("7646")
    lower_om_pins = [p.lower() for p in prof_omeprazole.precise_ingredients]
    assert "omeprazole magnesium" in lower_om_pins


def test_fetcher_substance_pools_and_separation(
    knowledge_buffer: KnowledgeBuffer,
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify strict separation, disjointness, and counts of participant and non-participant substances."""
    # 1. Participant pool
    assert len(ddi_fetcher.ddi_participants) == 1_606
    assert len(ddi_fetcher.candidate_pool) == 1_606
    assert set(ddi_fetcher.candidate_pool) == ddi_fetcher.ddi_participants

    # 2. Non-participant pool
    non_participants = ddi_fetcher.get_non_participant_substances()
    assert len(non_participants) == 16_771
    expected_non_participants = (
        knowledge_buffer.substance_loader - ddi_fetcher.ddi_participants
    )
    assert non_participants == expected_non_participants
    assert len(ddi_fetcher.pure_negative_pool) == 16_771
    assert set(ddi_fetcher.pure_negative_pool) == expected_non_participants

    # 3. Strict disjointness invariant: participant ∩ non_participant = ∅
    assert ddi_fetcher.ddi_participants.isdisjoint(non_participants)
    assert set(ddi_fetcher.candidate_pool).isdisjoint(
        set(ddi_fetcher.pure_negative_pool)
    )

    # 4. Deterministic ordering: pure_negative_pool is sorted canonically by RxCUI
    assert ddi_fetcher.pure_negative_pool == tuple(
        sorted(ddi_fetcher.pure_negative_pool)
    )

    # 5. Strategy N2 (exclude_potential_positive_ins=True)
    fetcher_n2 = DDIFetcher.from_buffer(
        knowledge_buffer, exclude_potential_positive_ins=True
    )
    assert len(fetcher_n2.candidate_pool) == 1_600  # -6 active parent INs
    assert len(fetcher_n2.pure_negative_pool) == 16_727  # -44 non-active parent INs
    assert set(fetcher_n2.candidate_pool).isdisjoint(
        set(fetcher_n2.pure_negative_pool)
    )


def test_fetcher_lookup_table_api_and_no_graph_aliases(
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify lookup-table API methods and ensure legacy graph-analogy symbols are removed."""
    # DDIFetcher lookup-table methods
    all_pairs = ddi_fetcher.iter_ddi_pairs(require_rich_surface=False)
    assert len(all_pairs) == 133_455

    rich_pairs = ddi_fetcher.iter_ddi_pairs(require_rich_surface=True)
    assert 0 < len(rich_pairs) <= len(all_pairs)

    warfarin_partners = ddi_fetcher.get_interacting_partners("11289")
    assert len(warfarin_partners) > 0
    assert ddi_fetcher.interaction_count("11289") == len(warfarin_partners)
    assert "7646" in warfarin_partners  # omeprazole
    assert ddi_fetcher.partner_lookup["11289"] == warfarin_partners

    # Vocabulary and participant helpers
    assert ddi_fetcher.is_in_vocabulary("11289")
    assert ddi_fetcher.is_ddi_participant("11289")
    assert ddi_fetcher.is_in_vocabulary("236486")  # omeprazole magnesium in vocab
    assert not ddi_fetcher.is_ddi_participant("236486")  # but not a DDInter participant
    assert "236486" in ddi_fetcher.get_non_participant_substances()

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
        assert not hasattr(
            ddi_fetcher, legacy_attr
        ), f"Unexpected graph symbol: {legacy_attr}"
