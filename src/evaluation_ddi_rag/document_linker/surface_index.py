from __future__ import annotations

import ast
import csv
from dataclasses import dataclass, field

from evaluation_ddi_rag.config import DDI_CATEGORY_MAP, DatasetConfig
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer


@dataclass(frozen=True, slots=True)
class SurfaceLinkingIndex:
    """Read-only auxiliary lookup maps for surface narrowing and deterministic `doc_id` computation.

    Kept decoupled from `KnowledgeBuffer` so Stage 1 (`loaders/`), Stage 2 (`fetchers/`),
    and Stage 3 (`stages/`) remain 100% unmodified.

    Key Normalization Contract:
        - `brand_to_pin_rxcuis`, `product_to_pin_rxcuis`, `brand_to_product_rxcuis`,
          and `product_name_to_product_rxcui` are keyed by `.strip().lower()` surface strings.
        - `rxcui_pair_to_ddinter_ids` is keyed by canonical sorted `(min(a, b), max(a, b))`
          and stores canonical sorted `(min(id_a, id_b), max(id_a, id_b))`.
        - Note for K0 `PRODUCT` documents: `doc_id` hashes ONLY `[product_rxcui]`
          (not `[product_rxcui, brand_rxcui]`).
    """

    brand_to_pin_rxcuis: dict[str, tuple[str, ...]] = field(default_factory=dict)
    product_to_pin_rxcuis: dict[str, tuple[str, ...]] = field(default_factory=dict)
    brand_to_product_rxcuis: dict[str, tuple[str, ...]] = field(default_factory=dict)
    product_name_to_product_rxcui: dict[str, str] = field(default_factory=dict)
    rxcui_pair_to_ddinter_ids: dict[tuple[str, str], tuple[str, str]] = field(
        default_factory=dict
    )

    def get_pins_for_surface(
        self, entity_type: str, surface_form: str
    ) -> tuple[str, ...]:
        """Return candidate PIN RxCUIs associated with a Brand or Product surface string."""
        key = surface_form.strip().lower()
        if not key:
            return ()
        if entity_type == "Brand":
            return self.brand_to_pin_rxcuis.get(key, ())
        if entity_type == "Product":
            return self.product_to_pin_rxcuis.get(key, ())
        return ()

    def get_ddinter_ids(self, rxcui_a: str, rxcui_b: str) -> tuple[str, str] | None:
        """Return canonical sorted `(DDInterID_A, DDInterID_B)` for a resolved RxCUI pair."""
        pair_key = (rxcui_a, rxcui_b) if rxcui_a < rxcui_b else (rxcui_b, rxcui_a)
        return self.rxcui_pair_to_ddinter_ids.get(pair_key)

    def get_k0_product_rxcuis(
        self, entity_type: str, surface_form: str
    ) -> tuple[str, ...]:
        """Return deterministic K0 `product_rxcui` tuple for a Brand or Product surface form."""
        key = surface_form.strip().lower()
        if not key:
            return ()
        if entity_type == "Product":
            p_cui = self.product_name_to_product_rxcui.get(key)
            return (p_cui,) if p_cui is not None else ()
        if entity_type == "Brand":
            return self.brand_to_product_rxcuis.get(key, ())
        return ()

    @classmethod
    def from_config(
        cls,
        dataset_cfg: DatasetConfig,
        buffer: KnowledgeBuffer,
    ) -> SurfaceLinkingIndex:
        """Build SurfaceLinkingIndex from RxNorm brand/products and DDInter 2.0 CSVs."""
        brand_to_pin_sets: dict[str, set[str]] = {}
        product_to_pin_sets: dict[str, set[str]] = {}
        brand_to_prod_sets: dict[str, set[str]] = {}
        product_name_to_cui: dict[str, str] = {}

        # 1. Parse rx_norm_brand_products.csv
        with open(dataset_cfg.rxnorm_brand_products, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                brand_name = row.get("name", "").strip()
                prod_name = row.get("product_name", "").strip()
                prod_cui = row.get("product_rxcui", "").strip()
                raw_in = row.get("ingredients", "").strip()
                raw_pin = row.get("precise_ingredients", "").strip()

                try:
                    in_list = ast.literal_eval(raw_in) if raw_in else []
                except (ValueError, SyntaxError):
                    in_list = []
                try:
                    pin_list = ast.literal_eval(raw_pin) if raw_pin else []
                except (ValueError, SyntaxError):
                    pin_list = []

                in_cuis = {
                    x["rx_cui"].strip()
                    for x in in_list
                    if isinstance(x, dict)
                    and "rx_cui" in x
                    and str(x["rx_cui"]).strip()
                }
                pin_cuis = {
                    x["rx_cui"].strip()
                    for x in pin_list
                    if isinstance(x, dict)
                    and "rx_cui" in x
                    and str(x["rx_cui"]).strip()
                }

                # Single-ingredient products
                if len(in_cuis) == 1 and " / " not in prod_name and prod_name:
                    p_key = prod_name.lower()
                    if prod_cui:
                        product_name_to_cui[p_key] = prod_cui
                    if pin_cuis:
                        product_to_pin_sets.setdefault(p_key, set()).update(pin_cuis)

                # Single-ingredient brands
                if (
                    brand_name
                    and buffer.is_single_ingredient_brand(brand_name)
                    and len(in_cuis) == 1
                ):
                    b_key = brand_name.lower()
                    if prod_cui:
                        brand_to_prod_sets.setdefault(b_key, set()).add(prod_cui)
                    if pin_cuis:
                        brand_to_pin_sets.setdefault(b_key, set()).update(pin_cuis)

        brand_to_pin_rxcuis = {
            k: tuple(sorted(v)) for k, v in brand_to_pin_sets.items()
        }
        product_to_pin_rxcuis = {
            k: tuple(sorted(v)) for k, v in product_to_pin_sets.items()
        }
        brand_to_product_rxcuis = {
            k: tuple(sorted(v)) for k, v in brand_to_prod_sets.items()
        }

        # 2. Parse DDInter CSVs
        rxcui_pair_to_ddinter_ids: dict[tuple[str, str], tuple[str, str]] = {}
        csv_files = sorted(
            dataset_cfg.ddi_inter_dataset.glob("ddinter_downloads_code_*.csv")
        )
        if not csv_files:
            csv_files = sorted(dataset_cfg.ddi_inter_dataset.glob("*.csv"))

        for file_path in csv_files:
            stem = file_path.stem
            code = stem.split("_")[-1].upper()
            if code not in DDI_CATEGORY_MAP:
                continue

            with open(file_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    raw_drug_a = row.get("Drug_A", "").strip().lower()
                    raw_drug_b = row.get("Drug_B", "").strip().lower()
                    id_a = row.get("DDInterID_A", "").strip()
                    id_b = row.get("DDInterID_B", "").strip()
                    severity = row.get("Level", "").strip()

                    if (
                        not raw_drug_a
                        or not raw_drug_b
                        or not severity
                        or not id_a
                        or not id_b
                    ):
                        continue

                    rxcui_a = buffer.rxcui_substance_resolver.get(
                        raw_drug_a
                    ) or buffer.synonym_ref_loader.get(raw_drug_a)
                    rxcui_b = buffer.rxcui_substance_resolver.get(
                        raw_drug_b
                    ) or buffer.synonym_ref_loader.get(raw_drug_b)

                    if rxcui_a and rxcui_b and rxcui_a != rxcui_b:
                        pair_key = (
                            min(rxcui_a, rxcui_b),
                            max(rxcui_a, rxcui_b),
                        )
                        id_pair = (min(id_a, id_b), max(id_a, id_b))
                        rxcui_pair_to_ddinter_ids[pair_key] = id_pair

        return cls(
            brand_to_pin_rxcuis=brand_to_pin_rxcuis,
            product_to_pin_rxcuis=product_to_pin_rxcuis,
            brand_to_product_rxcuis=brand_to_product_rxcuis,
            product_name_to_product_rxcui=product_name_to_cui,
            rxcui_pair_to_ddinter_ids=rxcui_pair_to_ddinter_ids,
        )
