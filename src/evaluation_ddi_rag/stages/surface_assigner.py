from __future__ import annotations

import random
from collections.abc import Sequence

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import EvalEntity


class SurfaceAssigner:
    """Stateless reference-concept surface-form assigner.

    Shared by Stage 3 (MixedComplexitySampler) and Stage 4 (HighLevelSampler)
    to map an RxCUI to either its Canonical name or a non-canonical Alias
    (single-ingredient Brand, Synonym, or single-ingredient Product).
    Never uses PreciseIngredient reference concepts.
    """

    def __init__(self, buffer: KnowledgeBuffer) -> None:
        """Initialize SurfaceAssigner from a loaded KnowledgeBuffer.

        Args:
            buffer: Stage 1 KnowledgeBuffer containing RxNorm brand, product,
                and synonym lookup tables.
        """
        self.buffer = buffer

    def canonical_name(self, rxcui: str) -> str:
        """Return the canonical substance name (IN or PIN) for an RxCUI.

        Args:
            rxcui: RxNorm concept identifier (e.g., '7646' for omeprazole).
        """
        concept = self.buffer.rxcui_to_substance_concept.get(rxcui)
        return concept.name if concept is not None else ""

    def get_single_brands(self, rxcui: str) -> tuple[str, ...]:
        """Return sorted single-ingredient commercial brand names for an RxCUI.

        Filters out multi-ingredient combination brands so a brand name always
        maps unambiguously to a single active substance, while respecting the
        configured K2 `PRODUCT_CAP` window when populated on `KnowledgeBuffer`.

        Args:
            rxcui: RxNorm concept identifier.
        """
        source_map = (
            self.buffer.capped_brand_ref_concept
            if self.buffer.capped_brand_ref_concept is not None
            else self.buffer.brand_ref_concept
        )
        raw_brands = source_map.get(rxcui, ())
        single_brands = [
            b for b in raw_brands if self.buffer.is_single_ingredient_brand(b)
        ]
        return tuple(sorted(set(single_brands)))

    def get_single_products(self, rxcui: str) -> tuple[str, ...]:
        """Return sorted single-ingredient clinical product strings for an RxCUI.

        Filters out combination products containing ' / ', while respecting the
        configured K2 `PRODUCT_CAP` window when populated on `KnowledgeBuffer`.

        Args:
            rxcui: RxNorm concept identifier.
        """
        source_map = (
            self.buffer.capped_product_ref_concept
            if self.buffer.capped_product_ref_concept is not None
            else self.buffer.product_ref_concept
        )
        raw_prods = source_map.get(rxcui, ())
        single_prods = [p for p in raw_prods if " / " not in p]
        return tuple(sorted(set(single_prods)))

    def get_synonyms(self, rxcui: str) -> tuple[str, ...]:
        """Return sorted RxNorm synonym strings for an RxCUI.

        Args:
            rxcui: RxNorm concept identifier.
        """
        raw_syns = self.buffer.synonym_ref_concept.get(rxcui, ())
        return tuple(sorted(set(raw_syns)))

    def has_alias(self, rxcui: str) -> bool:
        """Check whether an RxCUI has at least one Brand, Synonym, or Product alias.

        Used by Stage 3 and Stage 4 to build `alias_rxcuis` before topology sampling.

        Args:
            rxcui: RxNorm concept identifier to check.
        """
        return bool(
            self.get_single_brands(rxcui)
            or self.get_synonyms(rxcui)
            or self.get_single_products(rxcui)
        )

    def assign_canonical(self, rxcui: str) -> EvalEntity:
        """Assign the canonical ingredient surface form to an RxCUI.

        Used by Stage 3 for the single Canonical slot in a mixed-complexity group.

        Args:
            rxcui: RxNorm concept identifier.
        """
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
        """Assign a non-canonical alias surface form (Brand, Synonym, or Product).

        Shared by:
            - Stage 3 (MixedComplexitySampler): rotates `priority` across
              ('Brand', 'Product', 'Synonym'), ('Product', 'Brand', 'Synonym'),
              and ('Synonym', 'Brand', 'Product') for surface diversity.
            - Stage 4 (HighLevelSampler): uses default `priority=('Brand', 'Synonym', 'Product')`
              so commercial brands and clinical synonyms are preferred first.

        Args:
            rxcui: RxNorm concept identifier (must satisfy `has_alias(rxcui) == True`).
            rng: Deterministic random generator used to pick one surface string
                from the chosen category.
            priority: Ordered preference of alias categories to try first. Any
                omitted category from ('Brand', 'Synonym', 'Product') is appended
                automatically as a fallback.

        Returns:
            EvalEntity with `entity_type` in {'Brand', 'Synonym', 'Product'}.
        """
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
