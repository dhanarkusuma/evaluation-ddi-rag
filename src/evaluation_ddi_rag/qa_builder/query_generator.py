from __future__ import annotations

import random
from collections.abc import Sequence

from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.stages.models import PairTopology

# Polarity-neutral templates for 2-drug groups (shared identically across positive 'pair' and negative 'pair')
TEMPLATES_2_DRUG: tuple[str, ...] = (
    "Can {drug_a} and {drug_b} be safely administered together, and are there any known drug-drug interactions?",
    "A patient is currently taking {drug_a}. What are the potential drug interaction risks if {drug_b} is co-prescribed?",
    "Is there any documented clinical interaction between {drug_a} and {drug_b}?",
    "Please evaluate the drug interaction profile for a patient concurrently prescribed {drug_a} and {drug_b}.",
    "What drug-drug interactions, if any, should be monitored when administering {drug_a} alongside {drug_b}?",
    "Evaluate whether {drug_a} has any significant interactions with {drug_b}.",
    "Are there known interaction concerns or adverse combinations when using {drug_a} with {drug_b}?",
    "Assess potential drug-drug interactions between {drug_a} and {drug_b} in concurrent therapy.",
)

# Polarity-neutral templates for 3-drug groups (shared identically across positive 3-drug groups and 'negative_multi')
TEMPLATES_3_DRUG: tuple[str, ...] = (
    "A patient is concurrently prescribed {drug_a}, {drug_b}, and {drug_c}. Are there any known drug-drug interactions between these medications?",
    "Please evaluate the interaction risks for a multi-drug regimen consisting of {drug_a}, {drug_b}, and {drug_c}.",
    "What drug-drug interactions should a clinician watch for when administering {drug_a}, {drug_b}, and {drug_c} together?",
    "Can {drug_a}, {drug_b}, and {drug_c} be safely co-administered, and are there any documented pairwise interactions between them?",
    "Is there any clinically significant interaction within the combination of {drug_a}, {drug_b}, and {drug_c}?",
    "Review the potential drug-drug interaction profile for a patient taking {drug_a}, {drug_b}, and {drug_c} simultaneously.",
    "Assess pairwise drug interaction risks among {drug_a}, {drug_b}, and {drug_c} in a polypharmacy regimen.",
    "Are there any documented pharmacological interactions among {drug_a}, {drug_b}, and {drug_c} when taken together?",
)


def format_entity_surface(entity: EvalEntity) -> str:
    """Format entity surface forms cleanly, quoting verbose Product/dosage strings if needed."""
    raw = entity.surface_form.strip()
    is_product_like = (
        entity.entity_type == "Product"
        or ("[" in raw and "]" in raw)
        or ("/" in raw and any(c.isdigit() for c in raw))
    )
    if is_product_like and not (raw.startswith('"') and raw.endswith('"')):
        return f'"{raw}"'
    return raw


def build_clinical_query(
    entities: Sequence[EvalEntity],
    topology: PairTopology | str | None = None,
    *,
    rng: random.Random | None = None,
) -> str:
    """Deterministically synthesize a polarity-neutral clinical query for a drug entity group."""
    active_rng = rng if rng is not None else random.Random(42)
    n = len(entities)
    formatted = [format_entity_surface(e) for e in entities]

    if n == 2:
        template = active_rng.choice(TEMPLATES_2_DRUG)
        return template.format(drug_a=formatted[0], drug_b=formatted[1])

    if n == 3:
        template = active_rng.choice(TEMPLATES_3_DRUG)
        return template.format(drug_a=formatted[0], drug_b=formatted[1], drug_c=formatted[2])

    if n == 1:
        return f"Evaluate the drug interaction profile and potential contraindications for {formatted[0]}."

    regimen = ", ".join(formatted[:-1]) + f", and {formatted[-1]}"
    return f"Evaluate potential pairwise drug-drug interactions for a patient concurrently taking {regimen}."


class ClinicalQueryBuilder:
    """Callable query synthesis builder suitable for passing to `QAEnricher.enrich_groups`."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def __call__(self, item: QABenchmarkItem) -> str:
        return build_clinical_query(item.entities, item.topology, rng=self.rng)
