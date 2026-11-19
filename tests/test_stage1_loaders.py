from __future__ import annotations

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer


def test_substance_loader_counts(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify len(buffer.substance_loader) == 18_377 (14,718 IN + 3,659 PIN)."""
    summary = knowledge_buffer.summary()
    assert summary["in_substances"] == 14_718
    assert summary["pin_substances"] == 3_659
    assert summary["total_substances"] == 18_377
    assert len(knowledge_buffer.substance_loader) == 18_377


def test_ddi_loader_counts_and_breakdown(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify len(buffer.ddi_loader) == 133_455 with exact breakdown:

    129,310 IN–IN, 4,121 IN–PIN, and 24 PIN–PIN.
    """
    summary = knowledge_buffer.summary()
    assert summary["unique_ddi_pairs"] == 133_455
    assert len(knowledge_buffer.ddi_loader) == 133_455
    assert summary["in_in_pairs"] == 129_310
    assert summary["in_pin_pairs"] == 4_121
    assert summary["pin_pin_pairs"] == 24
    assert summary["resolved_ddi_rows"] == 184_246


def test_brand_ref_concept_filters(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify single-IN brands (4,034) and single-PIN brands (1,204).

    Includes Coumadin (11289), Prilosec (7646), Tylenol (161), Advil (5640),
    and Edarbi (1091642) while excluding Edarbyclor.
    """
    summary = knowledge_buffer.summary()
    assert summary["single_in_brands"] == 4_034
    assert summary["single_pin_brands"] == 1_204

    # Single-IN brands check
    assert "Coumadin" in knowledge_buffer.brand_ref_concept.get("11289", [])
    assert "Prilosec" in knowledge_buffer.brand_ref_concept.get("7646", [])
    assert "Tylenol" in knowledge_buffer.brand_ref_concept.get("161", [])
    assert "Advil" in knowledge_buffer.brand_ref_concept.get("5640", [])

    # Single-PIN brand check
    assert "Edarbi" in knowledge_buffer.brand_ref_concept.get("1091642", [])
    # 2-drug combination brand must be excluded
    all_brands_in_buf = [
        b for brands in knowledge_buffer.brand_ref_concept.values() for b in brands
    ]
    assert "Edarbyclor" not in all_brands_in_buf


def test_unknown_severity_retained(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify 'Unknown' severity interactions (e.g.

    ('161', '7646') for acetaminophen–omeprazole in code_A.csv)
    are present in buffer.ddi_loader with severity == 'Unknown'.
    """
    pair = ("161", "7646")  # min, max
    assert pair in knowledge_buffer.ddi_loader
    severities = [fact.severity for fact in knowledge_buffer.ddi_loader[pair]]
    assert "Unknown" in severities
