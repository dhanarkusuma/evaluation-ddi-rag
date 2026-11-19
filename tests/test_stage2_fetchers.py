from __future__ import annotations

import random
import time

from evaluation_ddi_rag.fetchers.negative import NegativeDDIFetcher
from evaluation_ddi_rag.fetchers.positive import PositiveDDIFetcher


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
    """Verify 100% of pairs and triplets returned by sample_hard_negative_2hop_pairs

    and sample_safe_triplets pass is_negative_pair in < 1 second.
    """
    rng = random.Random(42)

    # 1. 2-hop hard negative pairs
    t0 = time.perf_counter()
    pairs = neg_fetcher.sample_hard_negative_2hop_pairs(count=100, rng=rng, require_rich_surface=True)
    t1 = time.perf_counter()
    assert len(pairs) == 100
    assert (t1 - t0) < 1.0, f"2-hop sampling took {t1 - t0:.4f}s, expected < 1s"
    for u, w in pairs:
        assert neg_fetcher.is_negative_pair(u, w)
        assert u != w

    # 2. Safe triplets
    t0 = time.perf_counter()
    triplets = neg_fetcher.sample_safe_triplets(count=100, rng=rng, require_rich_surface=True)
    t1 = time.perf_counter()
    assert len(triplets) == 100
    assert (t1 - t0) < 1.0, f"Triplet sampling took {t1 - t0:.4f}s, expected < 1s"
    for u, v, w in triplets:
        assert neg_fetcher.is_negative_pair(u, v)
        assert neg_fetcher.is_negative_pair(v, w)
        assert neg_fetcher.is_negative_pair(u, w)
        assert len({u, v, w}) == 3
