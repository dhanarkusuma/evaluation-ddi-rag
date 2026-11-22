from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ReferenceConceptsResult:
    precise_ref_concept: dict[str, list[str]]
    brand_ref_concept: dict[str, list[str]]
    product_ref_concept: dict[str, list[str]]
    single_in_brands: set[str]
    single_pin_brands: set[str]
    brand_rxcui_to_in: dict[str, str]
    homogeneous_brands: set[str]


def load_precise_ref_concept(precise_ingredients_path: Path) -> dict[str, list[str]]:
    """Load precise_ref_concept mapping: IN rxcui -> list of PIN names."""
    precise_ref_concept: dict[str, list[str]] = {}
    seen_pin_names: dict[str, set[str]] = {}

    with open(precise_ingredients_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            in_cui = row["rxcui_ingredient"].strip()
            pin_name = row["name"].strip()
            if not in_cui or not pin_name:
                continue

            seen = seen_pin_names.setdefault(in_cui, set())
            pin_lower = pin_name.lower()
            if pin_lower not in seen:
                seen.add(pin_lower)
                precise_ref_concept.setdefault(in_cui, []).append(pin_name)

    return precise_ref_concept


def load_brand_and_product_ref_concepts(
    brand_products_path: Path,
) -> tuple[
    dict[str, list[str]],
    dict[str, list[str]],
    set[str],
    set[str],
    dict[str, str],
    set[str],
]:
    """Load brand_ref_concept and product_ref_concept for IN and PIN keys.

    Brand Filter:
      - All homogeneous brands (where all products under that brand share the exact same
        active ingredient formulation) are indexed under each of their constituent IN and PIN keys.
      - Tracks single_in_brands (len(in_set) == 1) and single_pin_brands (single_in_brands and len(pin_set) == 1)
        for 1-to-1 surface replacement prioritization.
      - Tracks all homogeneous_brands.

    Product Filter:
      - Every product row in rx_norm_brand_products.csv is indexed under all of its constituent
        active ingredients (IN) and precise ingredients (PIN) without single-substance restriction.

    Returns:
      (brand_ref_concept, product_ref_concept, single_in_brands, single_pin_brands, brand_rxcui_to_in, homogeneous_brands)
    """
    brand_ref_concept: dict[str, list[str]] = {}
    product_ref_concept: dict[str, list[str]] = {}
    single_in_brands: set[str] = set()
    single_pin_brands: set[str] = set()
    homogeneous_brands: set[str] = set()
    brand_rxcui_to_in: dict[str, str] = {}

    # mapping between `brand_name` with its product's compositions
    brand_in_sets: dict[str, set[frozenset[str]]] = {}
    brand_pin_sets: dict[str, set[frozenset[str]]] = {}

    # mapping between `brand_cui` with its product's IN tty compositions
    brand_cui_in_sets: dict[str, set[frozenset[str]]] = {}

    product_cui_in_sets: dict[str, str] = {}

    seen_products: dict[str, set[str]] = {}
    seen_brands: dict[str, set[str]] = {}

    with open(brand_products_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            brand_cui = row.get("rx_cui", "").strip()
            brand_name = row["name"].strip()
            product_cui = row.get("product_rxcui", "").strip()
            product_name = row["product_name"].strip()

            raw_in = row["ingredients"].strip()
            raw_pin = row["precise_ingredients"].strip()

            try:
                in_list = ast.literal_eval(raw_in) if raw_in else []
            except (ValueError, SyntaxError):
                in_list = []
            try:
                pin_list = ast.literal_eval(raw_pin) if raw_pin else []
            except (ValueError, SyntaxError):
                pin_list = []

            in_cuis = frozenset(
                x["rx_cui"].strip()
                for x in in_list
                if isinstance(x, dict) and "rx_cui" in x
            )
            pin_cuis = frozenset(
                x["rx_cui"].strip()
                for x in pin_list
                if isinstance(x, dict) and "rx_cui" in x
            )

            brand_in_sets.setdefault(brand_name, set()).add(in_cuis)
            brand_pin_sets.setdefault(brand_name, set()).add(pin_cuis)

            if brand_cui:
                brand_cui_in_sets.setdefault(brand_cui, set()).add(in_cuis)

            if len(in_cuis) == 1:
                in_cui = next(iter(in_cuis))
                if product_cui:
                    product_cui_in_sets[product_cui] = in_cui

            # Product indexing: all products under all constituent IN and PIN keys
            for in_cui in in_cuis:
                p_seen = seen_products.setdefault(in_cui, set())
                if product_name.lower() not in p_seen:
                    p_seen.add(product_name.lower())
                    product_ref_concept.setdefault(in_cui, []).append(product_name)

            for pin_cui in pin_cuis:
                p_seen = seen_products.setdefault(pin_cui, set())
                if product_name.lower() not in p_seen:
                    p_seen.add(product_name.lower())
                    product_ref_concept.setdefault(pin_cui, []).append(product_name)

    # Brand indexing:
    # 1. Homogeneous IN brands: all products under brand share the exact same IN formulation
    for brand_name, in_sets in brand_in_sets.items():
        if len(in_sets) == 1:
            homogeneous_brands.add(brand_name)
            in_set = next(iter(in_sets))
            if len(in_set) == 1:
                single_in_brands.add(brand_name)
                # Check for single-PIN brand: brand is single-IN and all products share exact same single PIN
                pin_sets = brand_pin_sets.get(brand_name, set())
                if len(pin_sets) == 1:
                    pin_set = next(iter(pin_sets))
                    if len(pin_set) == 1:
                        single_pin_brands.add(brand_name)

            for in_cui in in_set:
                b_seen = seen_brands.setdefault(in_cui, set())
                if brand_name.lower() not in b_seen:
                    b_seen.add(brand_name.lower())
                    brand_ref_concept.setdefault(in_cui, []).append(brand_name)

    # 2. Homogeneous PIN brands: all products under brand share the exact same non-empty PIN formulation
    for brand_name, pin_sets in brand_pin_sets.items():
        if len(pin_sets) == 1:
            pin_set = next(iter(pin_sets))
            if pin_set:
                for pin_cui in pin_set:
                    b_seen = seen_brands.setdefault(pin_cui, set())
                    if brand_name.lower() not in b_seen:
                        b_seen.add(brand_name.lower())
                        brand_ref_concept.setdefault(pin_cui, []).append(brand_name)

    # Populate brand_rxcui_to_in for homogeneous single-IN brands
    for b_cui, in_sets in brand_cui_in_sets.items():
        if len(in_sets) == 1 and len(next(iter(in_sets))) == 1:
            brand_rxcui_to_in[b_cui] = next(iter(next(iter(in_sets))))

    # Also include product_cui_in_sets
    brand_rxcui_to_in.update(product_cui_in_sets)

    return (
        brand_ref_concept,
        product_ref_concept,
        single_in_brands,
        single_pin_brands,
        brand_rxcui_to_in,
        homogeneous_brands,
    )


def load_reference_concepts(
    precise_ingredients_path: Path,
    brand_products_path: Path,
) -> ReferenceConceptsResult:
    """Convenience function loading all reference concepts."""
    precise_ref = load_precise_ref_concept(precise_ingredients_path)
    (
        brand_ref,
        product_ref,
        single_in_brands,
        single_pin_brands,
        brand_rxcui_to_in,
        homogeneous_brands,
    ) = load_brand_and_product_ref_concepts(brand_products_path)
    return ReferenceConceptsResult(
        precise_ref_concept=precise_ref,
        brand_ref_concept=brand_ref,
        product_ref_concept=product_ref,
        single_in_brands=single_in_brands,
        single_pin_brands=single_pin_brands,
        brand_rxcui_to_in=brand_rxcui_to_in,
        homogeneous_brands=homogeneous_brands,
    )
