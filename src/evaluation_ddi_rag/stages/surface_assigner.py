from __future__ import annotations

import random
from collections.abc import Sequence

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import EvalEntity


class SurfaceAssigner:
    """Stateless reference-concept surface-form assigner.

    Assigns canonical, mixed non-canonical, and high-level surface forms to substances.
    Under Phase 1 constraints, uses single-ingredient Brand, single-ingredient Product,
    and Synonym only (zero usage of precise ingredient reference concepts).
    """

    def __init__(self, buffer: KnowledgeBuffer) -> None:
        self.buffer = buffer

    def canonical_name(self, rxcui: str) -> str:
        """Return canonical name for substance RxCUI."""
        concept = self.buffer.rxcui_to_substance_concept.get(rxcui)
        return concept.name if concept is not None else ""

    def get_single_brands(
        self, rxcui: str, lexically_distinct: bool = False
    ) -> tuple[str, ...]:
        """Return single-ingredient brand names for substance RxCUI."""
        raw_brands = self.buffer.brand_ref_concept.get(rxcui, ())
        single_brands = [
            b for b in raw_brands if self.buffer.is_single_ingredient_brand(b)
        ]
        if lexically_distinct:
            cname = self.canonical_name(rxcui).lower()
            single_brands = [b for b in single_brands if cname not in b.lower()]
        return tuple(sorted(set(single_brands)))

    def get_single_products(
        self, rxcui: str, lexically_distinct: bool = False
    ) -> tuple[str, ...]:
        """Return single-ingredient product names for substance RxCUI."""
        raw_prods = self.buffer.product_ref_concept.get(rxcui, ())
        single_prods = [p for p in raw_prods if " / " not in p]
        if lexically_distinct:
            cname = self.canonical_name(rxcui).lower()
            single_prods = [p for p in single_prods if cname not in p.lower()]
        return tuple(sorted(set(single_prods)))

    def get_synonyms(
        self, rxcui: str, lexically_distinct: bool = False
    ) -> tuple[str, ...]:
        """Return synonyms for substance RxCUI."""
        raw_syns = self.buffer.synonym_ref_concept.get(rxcui, ())
        syns = list(raw_syns)
        if lexically_distinct:
            cname = self.canonical_name(rxcui).lower()
            syns = [s for s in syns if cname not in s.lower()]
        return tuple(sorted(set(syns)))

    def can_support_high_level(self, rxcui: str) -> bool:
        """Return True iff rxcui has at least one lexically distinct Phase 1 surface form."""
        return bool(
            self.get_single_brands(rxcui, lexically_distinct=True)
            or self.get_synonyms(rxcui, lexically_distinct=True)
            or self.get_single_products(rxcui, lexically_distinct=True)
        )

    def can_support_mixed_non_canonical(self, rxcui: str) -> bool:
        """Return True iff rxcui has at least one Phase 1 non-canonical surface form."""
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

    def assign_mixed_non_canonical(
        self,
        rxcui: str,
        rng: random.Random | None = None,
        preferred_order: Sequence[str] = ("Brand", "Product", "Synonym"),
    ) -> EvalEntity:
        """Assign a Phase 1 non-canonical surface form (Brand, Product, or Synonym).

        Follows preferred_order with deterministic fallback.
        Never assigns PreciseIngredient in Phase 1.
        """
        if rng is None:
            rng = random.Random(42)

        cname = self.canonical_name(rxcui)

        for ptype in preferred_order:
            if ptype == "Brand":
                brands = self.get_single_brands(rxcui)
                if brands:
                    return EvalEntity(
                        canonical_name=cname,
                        rxcui=rxcui,
                        surface_form=rng.choice(brands),
                        entity_type="Brand",
                    )
            elif ptype == "Product":
                prods = self.get_single_products(rxcui)
                if prods:
                    return EvalEntity(
                        canonical_name=cname,
                        rxcui=rxcui,
                        surface_form=rng.choice(prods),
                        entity_type="Product",
                    )
            elif ptype == "Synonym":
                syns = self.get_synonyms(rxcui)
                if syns:
                    return EvalEntity(
                        canonical_name=cname,
                        rxcui=rxcui,
                        surface_form=rng.choice(syns),
                        entity_type="Synonym",
                    )

        # Fallback to any available Phase 1 non-canonical form
        all_order = ("Brand", "Synonym", "Product")
        for ptype in all_order:
            if ptype not in preferred_order:
                if ptype == "Brand":
                    brands = self.get_single_brands(rxcui)
                    if brands:
                        return EvalEntity(
                            canonical_name=cname,
                            rxcui=rxcui,
                            surface_form=rng.choice(brands),
                            entity_type="Brand",
                        )
                elif ptype == "Product":
                    prods = self.get_single_products(rxcui)
                    if prods:
                        return EvalEntity(
                            canonical_name=cname,
                            rxcui=rxcui,
                            surface_form=rng.choice(prods),
                            entity_type="Product",
                        )
                elif ptype == "Synonym":
                    syns = self.get_synonyms(rxcui)
                    if syns:
                        return EvalEntity(
                            canonical_name=cname,
                            rxcui=rxcui,
                            surface_form=rng.choice(syns),
                            entity_type="Synonym",
                        )

        raise ValueError(
            f"Substance {rxcui} ({cname}) has no Phase 1 non-canonical surface forms."
        )

    def assign_high_level(
        self,
        rxcui: str,
        rng: random.Random | None = None,
    ) -> EvalEntity:
        """Assign a strictly lexically distinct Phase 1 surface form.

        Enforces canonical_name.lower() not in surface_form.lower().
        Priority: lexically distinct single-ingredient Brand ->
                  lexically distinct Synonym ->
                  lexically distinct single-ingredient Product.
        """
        if rng is None:
            rng = random.Random(42)

        cname = self.canonical_name(rxcui)

        # 1. Lexically distinct single-ingredient Brand
        brands = self.get_single_brands(rxcui, lexically_distinct=True)
        if brands:
            return EvalEntity(
                canonical_name=cname,
                rxcui=rxcui,
                surface_form=rng.choice(brands),
                entity_type="Brand",
            )

        # 2. Lexically distinct Synonym
        syns = self.get_synonyms(rxcui, lexically_distinct=True)
        if syns:
            return EvalEntity(
                canonical_name=cname,
                rxcui=rxcui,
                surface_form=rng.choice(syns),
                entity_type="Synonym",
            )

        # 3. Lexically distinct single-ingredient Product
        prods = self.get_single_products(rxcui, lexically_distinct=True)
        if prods:
            return EvalEntity(
                canonical_name=cname,
                rxcui=rxcui,
                surface_form=rng.choice(prods),
                entity_type="Product",
            )

        raise ValueError(
            f"Substance {rxcui} ({cname}) cannot support high-level lexically distinct surface form."
        )
