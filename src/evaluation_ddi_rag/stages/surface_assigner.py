from __future__ import annotations

import random
from collections.abc import Sequence

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import EvalEntity


class SurfaceAssigner:
    """Stateless reference-concept surface-form assigner.

    Assigns canonical and alias (single-ingredient Brand, Synonym, or
    single-ingredient Product) surface forms to substances.
    Never uses PreciseIngredient reference concepts.
    """

    def __init__(self, buffer: KnowledgeBuffer) -> None:
        self.buffer = buffer

    def canonical_name(self, rxcui: str) -> str:
        """Return canonical name for substance RxCUI."""
        concept = self.buffer.rxcui_to_substance_concept.get(rxcui)
        return concept.name if concept is not None else ""

    def get_single_brands(self, rxcui: str) -> tuple[str, ...]:
        """Return single-ingredient brand names for substance RxCUI."""
        raw_brands = self.buffer.brand_ref_concept.get(rxcui, ())
        single_brands = [
            b for b in raw_brands if self.buffer.is_single_ingredient_brand(b)
        ]
        return tuple(sorted(set(single_brands)))

    def get_single_products(self, rxcui: str) -> tuple[str, ...]:
        """Return single-ingredient product names for substance RxCUI."""
        raw_prods = self.buffer.product_ref_concept.get(rxcui, ())
        single_prods = [p for p in raw_prods if " / " not in p]
        return tuple(sorted(set(single_prods)))

    def get_synonyms(self, rxcui: str) -> tuple[str, ...]:
        """Return synonyms for substance RxCUI."""
        raw_syns = self.buffer.synonym_ref_concept.get(rxcui, ())
        return tuple(sorted(set(raw_syns)))

    def has_alias(self, rxcui: str) -> bool:
        """Return True iff rxcui has at least one Brand, Synonym, or Product surface form."""
        return bool(
            self.get_single_brands(rxcui)
            or self.get_synonyms(rxcui)
            or self.get_single_products(rxcui)
        )

    def assign_canonical(self, rxcui: str) -> EvalEntity:
        """Assign canonical surface form to substance RxCUI."""
        cname = self.canonical_name(rxcui)
        return EvalEntity(
            canonical_name=cname,
            rxcui=rxcui,
            surface_form=cname,
            entity_type="Canonical",
        )

    def assign_alias(
        self,
        rxcui: str,
        rng: random.Random | None = None,
        priority: Sequence[str] = ("Brand", "Synonym", "Product"),
    ) -> EvalEntity:
        """Assign a non-canonical alias surface form (Brand, Synonym, or Product) following priority."""
        if rng is None:
            rng = random.Random(42)

        cname = self.canonical_name(rxcui)
        candidates_by_type: dict[str, tuple[str, ...]] = {
            "Brand": self.get_single_brands(rxcui),
            "Synonym": self.get_synonyms(rxcui),
            "Product": self.get_single_products(rxcui),
        }

        ordered_types = list(priority) + [
            t for t in ("Brand", "Synonym", "Product") if t not in priority
        ]
        for entity_type in ordered_types:
            options = candidates_by_type.get(entity_type, ())
            if options:
                return EvalEntity(
                    canonical_name=cname,
                    rxcui=rxcui,
                    surface_form=rng.choice(options),
                    entity_type=entity_type,
                )

        raise ValueError(
            f"Substance {rxcui} ({cname}) has no non-canonical alias surface forms."
        )
