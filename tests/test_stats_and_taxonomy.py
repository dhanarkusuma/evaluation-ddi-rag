from __future__ import annotations

import math

from evaluation_ddi_rag.evaluators import (
    DrugNormalizer,
    mcnemar_test,
    paired_bootstrap_mean_diff,
)
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder import GroundTruthInteraction, QABenchmarkItem
from evaluation_ddi_rag.reporters import (
    ComparativeReporter,
    ErrorTaxonomyClassifier,
)
from evaluation_ddi_rag.runners import (
    LLMInteractionItem,
    LLMOutput,
    QARunOutput,
    RunTelemetry,
)


def test_mcnemar_and_bootstrap_exactness() -> None:
    # 1. McNemar test symmetry and zero discordant pairs
    outcomes_a = [True] * 50 + [False] * 50
    outcomes_b = [True] * 50 + [False] * 50
    res_zero = mcnemar_test(outcomes_a, outcomes_b)
    assert res_zero.p_value == 1.0
    assert not res_zero.significant

    # Extreme discordance: 20 vs 0
    res_extreme = mcnemar_test([True] * 20, [False] * 20)
    assert res_extreme.p_value < 0.001
    assert res_extreme.significant

    # 2. Paired bootstrap test and 95% CI
    scores_a = [1.0] * 50 + [0.0] * 50
    scores_b = [0.0] * 50 + [0.0] * 50
    ci = paired_bootstrap_mean_diff(scores_a, scores_b, n_resamples=1000, seed=42)

    assert ci.p_value < 0.01
    assert math.isclose(ci.observed_delta, 0.5, abs_tol=1e-5)
    assert ci.ci_lower > 0.35
    assert ci.ci_upper < 0.65


def test_error_taxonomy_all_buckets_and_lucky_negative(
    ddi_fetcher: DDIFetcher,
) -> None:
    normalizer = DrugNormalizer(ddi_fetcher)
    classifier = ErrorTaxonomyClassifier(normalizer)

    # 1. SCHEMA_OR_PARSE_ERROR
    item1 = QABenchmarkItem(
        query_id="q_err_01",
        base_group_id="bg_01",
        sampling_type="one_interaction",
        topology="pair",
        is_negative=False,
        user_query="Query 1",
        entities=(EvalEntity("aspirin", "1191", "aspirin", "Canonical"),),
        ground_truth_interactions=(),
    )
    out1 = QARunOutput(
        query_id="q_err_01",
        system_name="sys",
        retrieved_context="",
        parse_error=True,
    )
    attr1 = classifier.classify_query(item1, out1)
    assert len(attr1.errors) == 1
    assert attr1.errors[0].bucket == "SCHEMA_OR_PARSE_ERROR"

    # 2. LUCKY_NEGATIVE_ON_LINKING_MISS
    # On a negative query where entity linking missed entities, LLM output has_interaction=False
    neg_item = QABenchmarkItem(
        query_id="q_err_02",
        base_group_id="bg_02",
        sampling_type="negative_interaction",
        topology="pair",
        is_negative=True,
        user_query="Query 2",
        entities=(EvalEntity("aspirin", "1191", "aspirin", "Canonical"),),
        ground_truth_interactions=(),
    )
    out2 = QARunOutput(
        query_id="q_err_02",
        system_name="kg_ddi",
        retrieved_context="UNRESOLVED_ENTITY",
        unresolved_mentions=["aspirin"],
        pairwise_statuses={"aspirin|other": "UNRESOLVED_ENTITY"},
        llm_output=LLMOutput(
            has_interaction=False,
            interactions=[],
            answer="No interaction found.",
        ),
    )
    attr2 = classifier.classify_query(neg_item, out2)
    assert attr2.lucky_negative_on_linking_miss is True
    assert attr2.has_error is False

    # 3. ENTITY_LINKING_MISS (on a positive query missed due to unresolved mentions)
    gt_pos = GroundTruthInteraction(
        sampled_rxcuis=("11289", "1191"),
        resolved_ddi_rxcuis=(("11289", "1191"),),
        canonical_names=("warfarin", "aspirin"),
        severity="Major",
        interaction_categories=("Metabolism",),
        resolution_type="IN-IN",
    )
    pos_item = QABenchmarkItem(
        query_id="q_err_03",
        base_group_id="bg_03",
        sampling_type="one_interaction",
        topology="pair",
        is_negative=False,
        user_query="Query 3",
        entities=(
            EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
            EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
        ),
        ground_truth_interactions=(gt_pos,),
    )
    out3 = QARunOutput(
        query_id="q_err_03",
        system_name="kg_ddi",
        retrieved_context="UNRESOLVED_ENTITY",
        unresolved_mentions=["warfarin"],
        pairwise_statuses={"warfarin|aspirin": "UNRESOLVED_ENTITY"},
        llm_output=LLMOutput(
            has_interaction=False,
            interactions=[],
            answer="No interaction found.",
        ),
    )
    attr3 = classifier.classify_query(pos_item, out3)
    assert any(e.bucket == "ENTITY_LINKING_MISS" for e in attr3.errors)


def test_comparative_reporter_slicing_and_markdown(
    ddi_fetcher: DDIFetcher,
) -> None:
    normalizer = DrugNormalizer(ddi_fetcher)
    reporter = ComparativeReporter(normalizer)

    gt = GroundTruthInteraction(
        sampled_rxcuis=("11289", "1191"),
        resolved_ddi_rxcuis=(("11289", "1191"),),
        canonical_names=("warfarin", "aspirin"),
        severity="Major",
        interaction_categories=("Metabolism",),
        resolution_type="IN-IN",
    )

    items = [
        QABenchmarkItem(
            query_id="q_01",
            base_group_id="bg_01",
            sampling_type="one_interaction",
            topology="pair",
            is_negative=False,
            user_query="Query 1",
            entities=(
                EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
                EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
            ),
            ground_truth_interactions=(gt,),
        ),
        QABenchmarkItem(
            query_id="q_02",
            base_group_id="bg_02",
            sampling_type="negative_interaction",
            topology="pair",
            is_negative=True,
            negative_subtype="hard_in_corpus",
            user_query="Query 2",
            entities=(
                EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
                EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
            ),
            ground_truth_interactions=(),
        ),
    ]

    runs_a = [
        QARunOutput(
            query_id="q_01",
            system_name="system_a",
            retrieved_context="Context 1",
            retrieved_pairs=[("1191", "11289")],
            llm_output=LLMOutput(
                has_interaction=True,
                interactions=[
                    LLMInteractionItem(
                        drug_a="warfarin",
                        drug_b="aspirin",
                        severity="Major",
                        interaction_categories=["Metabolism"],
                    )
                ],
                answer="Interacts.",
            ),
            telemetry=RunTelemetry(retrieval_latency_ms=10.0, generation_latency_ms=20.0, prompt_tokens=100),
        ),
        QARunOutput(
            query_id="q_02",
            system_name="system_a",
            retrieved_context="NO_DDI_FOUND",
            llm_output=LLMOutput(
                has_interaction=False,
                interactions=[],
                answer="No interaction.",
            ),
            telemetry=RunTelemetry(retrieval_latency_ms=8.0, generation_latency_ms=15.0, prompt_tokens=80),
        ),
    ]

    runs_b = [
        QARunOutput(
            query_id="q_01",
            system_name="system_b",
            retrieved_context="",
            llm_output=LLMOutput(
                has_interaction=False,
                interactions=[],
                answer="No interaction.",
            ),
            telemetry=RunTelemetry(retrieval_latency_ms=5.0, generation_latency_ms=10.0, prompt_tokens=50),
        ),
        QARunOutput(
            query_id="q_02",
            system_name="system_b",
            retrieved_context="",
            llm_output=LLMOutput(
                has_interaction=False,
                interactions=[],
                answer="No interaction.",
            ),
            telemetry=RunTelemetry(retrieval_latency_ms=5.0, generation_latency_ms=10.0, prompt_tokens=50),
        ),
    ]

    system_runs = {"system_a": runs_a, "system_b": runs_b}
    report = reporter.generate_report(items, system_runs)

    assert "overall" in report
    assert "by_category" in report
    assert "by_topology" in report
    assert "by_negative_subtype" in report
    assert "by_resolution_type" in report
    assert "statistical_tests" in report

    md = reporter.render_markdown(report)
    assert "DDI-RAG Benchmark v0.2.0: Comparative Evaluation Report" in md
    assert "system_a" in md
    assert "system_b" in md
    assert "Performance Sliced by Graph Topology" in md
    assert "Negative Rejection Sliced by Negative Subtype" in md
    assert "Pairwise & Evidence Recall Sliced by RxNorm Resolution Type" in md
    # Verify non-zero Retrieval Miss count for system_b is rendered (not silently 0)
    sys_b_tax_line = next(
        ln for ln in md.splitlines() if ln.startswith("| **system_b**") and "/" in ln
    )
    assert "| 1 |" in sys_b_tax_line
