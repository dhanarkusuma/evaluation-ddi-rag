from __future__ import annotations

from dataclasses import dataclass

from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.loaders.concepts import load_reference_concepts
from evaluation_ddi_rag.loaders.ddi import load_ddi_dataset
from evaluation_ddi_rag.loaders.resolver import SubstanceConcept, load_resolver_buffer
from evaluation_ddi_rag.models import CategorySeverity, UnresolvedDDIPair


@dataclass(frozen=True, slots=True)
class KnowledgeBuffer:
    # ddi_loader requirement
    rxcui_substance_resolver: dict[str, str]
    synonym_ref_loader: dict[str, str]

    # ddi positive & ddi negative requirement
    ddi_loader: dict[tuple[str, str], list[CategorySeverity]]
    unresolved_ddi_loader: dict[tuple[str, str], UnresolvedDDIPair]
    substance_loader: set[str]

    # surface_form requirement
    brand_ref_concept: dict[str, list[str]]
    product_ref_concept: dict[str, list[str]]
    precise_ref_concept: dict[str, list[str]]

    rxcui_to_substance_concept: dict[str, SubstanceConcept]
    synonym_ref_concept: dict[str, list[str]]
    single_in_brands: set[str]
    single_pin_brands: set[str]
    homogeneous_brands: set[str]
    pin_to_in_rxcui: dict[str, str]
    in_to_pin_rxcuis: dict[str, list[str]]
    resolved_ddi_rows: int
    unresolved_ddi_rows: int
    total_raw_ddi_rows: int

    @property
    def unique_unresolved_pairs(self) -> int:
        return len(self.unresolved_ddi_loader)

    @property
    def unique_ddi_pairs(self) -> int:
        return len(self.ddi_loader)

    def is_single_ingredient_brand(self, brand: str) -> bool:
        """Check if brand is a single-ingredient brand (1-to-1 formulation)."""
        return brand in self.single_in_brands or brand in self.single_pin_brands

    @classmethod
    def from_config(cls, config: DatasetConfig) -> KnowledgeBuffer:
        """Load and initialize KnowledgeBuffer from DatasetConfig."""
        resolver_result = load_resolver_buffer(
            ingredients_path=config.rxnorm_ingredients,
            precise_ingredients_path=config.rxnorm_precise_ingredient,
            ingredient_synonyms_path=config.rxnorm_ingredient_synonyms,
            precise_ingredient_synonyms_path=config.rxnorm_precise_ingredient_synonyms,
        )

        concepts_result = load_reference_concepts(
            precise_ingredients_path=config.rxnorm_precise_ingredient,
            brand_products_path=config.rxnorm_brand_products,
        )

        ddi_result = load_ddi_dataset(
            ddi_inter_dir=config.ddi_inter_dataset,
            rxcui_substance_resolver=resolver_result.rxcui_substance_resolver,
            synonym_ref_loader=resolver_result.synonym_ref_loader,
        )

        # Merge brand and product mappings to root IN into pin_to_in_rxcui mapping
        # so any non-canonical entity CUI (e.g. 203345 for Prilosec) resolves to its active ingredient
        full_pin_to_in = dict(resolver_result.pin_to_in_rxcui)
        for cui, in_cui in concepts_result.brand_rxcui_to_in.items():
            full_pin_to_in.setdefault(cui, in_cui)

        return cls(
            substance_loader=resolver_result.substance_loader,
            rxcui_substance_resolver=resolver_result.rxcui_substance_resolver,
            synonym_ref_loader=resolver_result.synonym_ref_loader,
            synonym_ref_concept=resolver_result.synonym_ref_concept,
            precise_ref_concept=concepts_result.precise_ref_concept,
            brand_ref_concept=concepts_result.brand_ref_concept,
            product_ref_concept=concepts_result.product_ref_concept,
            single_in_brands=concepts_result.single_in_brands,
            single_pin_brands=concepts_result.single_pin_brands,
            homogeneous_brands=concepts_result.homogeneous_brands,
            ddi_loader=ddi_result.ddi_loader,
            unresolved_ddi_loader=ddi_result.unresolved_ddi_loader,
            rxcui_to_substance_concept=resolver_result.rxcui_to_substance_concept,
            pin_to_in_rxcui=full_pin_to_in,
            in_to_pin_rxcuis=resolver_result.in_to_pin_rxcuis,
            resolved_ddi_rows=ddi_result.resolved_rows,
            unresolved_ddi_rows=ddi_result.unresolved_rows,
            total_raw_ddi_rows=ddi_result.total_raw_rows,
        )

    def summary(self) -> dict[str, int]:
        """Compute summary statistics for all loaded components."""
        in_substances = sum(
            1
            for cui, substance in self.rxcui_to_substance_concept.items()
            if substance.tty == "IN"
        )
        pin_substances = sum(
            1
            for cui, substance in self.rxcui_to_substance_concept.items()
            if substance.tty == "PIN"
        )
        total_substances = len(self.substance_loader)

        in_in_pairs = 0
        in_pin_pairs = 0
        pin_pin_pairs = 0

        for cui_a, cui_b in self.ddi_loader.keys():
            concept_a = self.rxcui_to_substance_concept.get(cui_a)
            concept_b = self.rxcui_to_substance_concept.get(cui_b)
            tty_a = concept_a.tty if concept_a is not None else ""
            tty_b = concept_b.tty if concept_b is not None else ""
            if tty_a == "IN" and tty_b == "IN":
                in_in_pairs += 1
            elif (tty_a == "IN" and tty_b == "PIN") or (
                tty_a == "PIN" and tty_b == "IN"
            ):
                in_pin_pairs += 1
            elif tty_a == "PIN" and tty_b == "PIN":
                pin_pin_pairs += 1

        return {
            "in_substances": in_substances,
            "pin_substances": pin_substances,
            "total_substances": total_substances,
            "homogeneous_brands": len(self.homogeneous_brands),
            "single_in_brands": len(self.single_in_brands),
            "single_pin_brands": len(self.single_pin_brands),
            "resolved_ddi_rows": self.resolved_ddi_rows,
            "unresolved_ddi_rows": self.unresolved_ddi_rows,
            "total_raw_ddi_rows": self.total_raw_ddi_rows,
            "unique_ddi_pairs": len(self.ddi_loader),
            "unique_unresolved_ddi_pairs": len(self.unresolved_ddi_loader),
            "unique_unresolved_pairs": len(self.unresolved_ddi_loader),
            "in_in_pairs": in_in_pairs,
            "in_pin_pairs": in_pin_pairs,
            "pin_pin_pairs": pin_pin_pairs,
        }
