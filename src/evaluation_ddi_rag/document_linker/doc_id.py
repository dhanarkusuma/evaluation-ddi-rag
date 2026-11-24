from __future__ import annotations

import hashlib
from collections.abc import Sequence


def generate_doc_id(
    doc_type: str,
    record_ids_or_concept_ids: Sequence[str],
    part: str = "0",
) -> str:
    """Generate a deterministic RAG corpus `doc_id` per specification.

    Formula:
        doc_id = "doc_" + sha256(f"{doc_type}|{','.join(sorted(ids))}|{part}")[:16]

    Verified 100% against live K0/K1/K2 corpora:
        - DDI (K0/K1/K2): generate_doc_id("DDI", [ddinter_id_a, ddinter_id_b], part="0")
        - INGREDIENT (K0): generate_doc_id("INGREDIENT", [concept_rxcui], part="0")
        - PRODUCT (K0): generate_doc_id("PRODUCT", [product_rxcui], part="0")
        - PRODUCT (K1): generate_doc_id("PRODUCT", [concept_rxcui], part="0")

    Args:
        doc_type: Corpus document type (e.g., "DDI", "INGREDIENT", "PRODUCT").
        record_ids_or_concept_ids: Non-empty sequence of record/concept identifiers.
        part: Chunk/part suffix string (defaults to "0").

    Returns:
        Deterministic document ID formatted as `doc_<16-hex-chars>`.

    Raises:
        ValueError: If `doc_type` is blank, `record_ids_or_concept_ids` is empty,
            or any identifier is blank.
    """
    normalized_type = doc_type.strip()
    if not normalized_type:
        raise ValueError("doc_type must be a non-empty string.")
    if not record_ids_or_concept_ids:
        raise ValueError("record_ids_or_concept_ids must not be empty.")

    cleaned_ids: list[str] = []
    for raw_id in record_ids_or_concept_ids:
        cleaned = raw_id.strip()
        if not cleaned:
            raise ValueError("record_ids_or_concept_ids must not contain blank IDs.")
        cleaned_ids.append(cleaned)

    sorted_ids = ",".join(sorted(cleaned_ids))
    content = f"{normalized_type}|{sorted_ids}|{part}"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}"
