# Loader Architecture Adjustment Plan: Multi-Substance References & Unresolved DDI Pairs

**Document Purpose:** Engineering specification and implementation plan for the loader adjustments specified in [`adjustment.md`](file:///home/dhanar/Projects/evaluation-ddi-rag/adjustment.md).  
**Author:** Senior Python Engineer & Senior AI Engineer  
**Target Repository:** `evaluation-ddi-rag`

---

## 1. Executive Summary & Synthesis of Adjustments

This plan defines the architectural adjustments to **Stage 1 (Stage Loader / `KnowledgeBuffer`)** based on the revised requirements in [`adjustment.md`](file:///home/dhanar/Projects/evaluation-ddi-rag/adjustment.md).

```mermaid
flowchart TD
    subgraph InputFiles["Raw Dataset Sources"]
        BP["rx_norm_brand_products.csv<br/>(9,686 product rows, 5,104 brands)"]
        DDI_RAW["ddinter_downloads_code_{A..V}.csv<br/>(222,383 raw interaction rows)"]
    end

    subgraph AdjustedLoaders["Adjusted Stage 1 Loaders"]
        BR["brand_ref_concept<br/>(Homogeneous brands across all product sizes: single & multi-substance)"]
        PR["product_ref_concept<br/>(Every product indexed under all its constituent IN and PIN substances)"]
        DDI_RES["ddi_loader<br/>(133,455 unique canonical pairs across 184,246 resolved rows)"]
        DDI_UNRES["unresolved_ddi_pair<br/>(26,780 unique pairs across 38,137 rows with unresolved participants)"]
    end

    subgraph DownstreamConsumers["Downstream Consumers"]
        RAG["Hybrid RAG Dataset Generator & Evaluator<br/>(Stages 2–5, K0/K1/K2)"]
        KG["DDI-KG Testbed for Unresolved Entity Resolution<br/>(DDI Knowledge Graph evaluation)"]
    end

    BP --> BR
    BP --> PR
    DDI_RAW --> DDI_RES
    DDI_RAW --> DDI_UNRES

    BR & PR & DDI_RES --> RAG
    DDI_UNRES --> KG
```

### The Three Core Adjustments:
1. **`brand_ref_concept`:** Expand from strictly single-substance brands (`len == 1`) to **all homogeneous brands** where all products under the brand share the same ingredient formulation, regardless of whether that formulation contains a single active ingredient or multiple active ingredients (e.g., combination drugs like *paracetamol + ibuprofen* under brand *X*).
2. **`product_ref_concept`:** Remove the single-substance filter and cross-product homogeneity constraint. Every product in `rx_norm_brand_products.csv` is indexed under **all of its constituent active ingredients (`IN`) and precise ingredients (`PIN`)**.
3. **`unresolved_ddi_pair`:** Add a dedicated loader structure to preserve the `38,137` DDInter 2.0 interaction rows where one or both participants cannot be resolved to RxNorm RxCUIs (spanning `26,780` unique drug pairs across `325` unresolved DDInter entities), specifically enabling downstream DDI Knowledge Graph (DDI-KG) evaluation.

---

## 2. Detailed Technical Audit & Before vs. After Analysis

### 2.1 `brand_ref_concept` (dict[str, list[str]])

#### Current Implementation (Strict Single-Substance Filter):
- Required `len(ingredient_set) == 1` and `len(unique_sets) == 1`.
- **Result:** Retained only `4,034` single-`IN` brands and `1,204` single-`PIN` brands.
- **Problem:** All `1,070` multi-ingredient combination brands (e.g., *Vicodin* $\rightarrow$ acetaminophen + hydrocodone, *Edarbyclor* $\rightarrow$ azilsartan medoxomil + chlorthalidone) were excluded, even when all products under the brand had an identical, consistent formulation.

#### Adjusted Specification (Homogeneous Formulation Filter):
- A brand is included if and only if **all products under that brand share the exact same set of active ingredients** (`len(unique_sets) == 1`).
- The ingredient set may contain **one or multiple substances** (`len(ingredient_set) >= 1`).
- For each substance `rxcui` in that homogeneous set, the brand is added to `brand_ref_concept[rxcui]`.
- Applied symmetrically for both:
  - **`IN` ingredients:** `brand_in_sets[brand]` has `len == 1`. For each `in_cui` in that set $\rightarrow$ `brand_ref_concept[in_cui].append(brand)`.
  - **`PIN` precise ingredients:** `brand_pin_sets[brand]` has `len == 1` and `len(pin_set) > 0`. For each `pin_cui` in that set $\rightarrow$ `brand_ref_concept[pin_cui].append(brand)`.

#### Empirical Dataset Validation:
Auditing `datasets/rxnorm/rx_norm_brand_products.csv` (`5,104` unique brands):
- **Total Homogeneous Brands:** `5,104` (`100%` of brands in RxNorm have an identical ingredient formulation across all their product forms!).
- **Breakdown:** `4,034` single-ingredient brands (`79.04%`) + `1,070` multi-ingredient combination brands (`20.96%`).
- **Index Coverage:**
  - `IN` keys with brands: increases from `1,650` to **`2,209` active substances**.
  - Total `IN` $\rightarrow$ brand links: increases from `4,034` to **`7,495` mappings**.
  - `PIN` keys with brands: increases to **`836` substances** with **`2,001` mappings**.

---

### 2.2 `product_ref_concept` (dict[str, list[str]])

#### Current Implementation:
- Required product rows to have `len(ingredients) == 1` or `len(precise_ingredients) == 1`.
- Multi-substance products were skipped.

#### Adjusted Specification:
- Every product in `rx_norm_brand_products.csv` is processed independently.
- No requirement that different products under the brand have matching formulations.
- For every product row:
  - For each `in_cui` in `row["ingredients"]` $\rightarrow$ `product_ref_concept[in_cui].append(product_name)`.
  - For each `pin_cui` in `row["precise_ingredients"]` $\rightarrow$ `product_ref_concept[pin_cui].append(product_name)`.

#### Empirical Dataset Validation:
- **Total Product Rows in CSV:** `9,686` unique products.
- **Index Coverage:**
  - `IN` keys with products: **`2,209` active substances** with **`12,880` product mappings**.
  - `PIN` keys with products: **`841` active precise ingredients** with **`3,772` product mappings**.
  - Zero products discarded (`100%` product preservation).

---

### 2.3 `unresolved_ddi_pair` (New Dedicated Loader)

#### Current Implementation:
- Silently discarded any row from `ddinter_downloads_code_{A..V}.csv` where `rxcui_a` or `rxcui_b` could not be resolved against `rxcui_substance_resolver` or `synonym_ref_loader`.

#### Adjusted Specification:
- Segregate resolved vs. unresolved rows during DDI parsing:
  - **`ddi_loader` (Resolved Canonical Pairs):** Retains strictly the `184,246` rows (`133,455` unique pairs) where **both** participants resolve to canonical `IN` or `PIN` RxCUIs.
  - **`unresolved_ddi_loader` (Unresolved Pairs):** Stores the `38,137` rows where **at least one** participant cannot be resolved to an RxNorm RxCUI.
- Each unresolved record preserves:
  - Participant A: `DDInterID_A`, `Drug_A`, resolved `rxcui_a` (`str | None`)
  - Participant B: `DDInterID_B`, `Drug_B`, resolved `rxcui_b` (`str | None`)
  - Deduplicated `CategorySeverity(source_code, category, severity)` facts.

#### Empirical Dataset Validation:
Auditing all 8 DDInter 2.0 files (`222,383` total raw rows):
- **Total Unique Drugs in DDInter:** `1,939` drugs (`1,614` resolved to RxCUI, `325` unresolved).
- **Total Unresolved Interaction Rows:** `38,137` rows (`17.15%` of DDInter).
  - **1 Resolved + 1 Unresolved:** `35,856` rows (`94.02%` of unresolved rows, e.g., *Dolutegravir* [`1433868`] $\leftrightarrow$ *Calcium glubionate anhydrous* [`None`]).
  - **Both Unresolved:** `2,281` rows (`5.98%` of unresolved rows).
- **Unique Unresolved Pairs:** Exactly **`26,780` unique pairs** (whether keyed by canonical `DDInterID` tuple or lowercased drug name tuple, verifying a strict 1-to-1 bijection).
- **Data Completeness:** `184,246 (resolved) + 38,137 (unresolved) = 222,383` (`100.00%` raw row accounting).

---

## 3. Data Models & Type Contracts (`src/evaluation_ddi_rag/models.py`)

To cleanly support `unresolved_ddi_pair` without polluting the canonical `ddi_loader` contract, we define typed, frozen, slotted models:

```python
@dataclass(frozen=True, slots=True)
class DDIParticipant:
    """Represents a drug participant in an unresolved DDI record."""
    ddinter_id: str          # e.g., "DDInter582"
    drug_name: str           # e.g., "Dolutegravir"
    rxcui: str | None        # Origin IN/PIN RxCUI if resolved, None if unresolved

    @property
    def is_resolved(self) -> bool:
        return self.rxcui is not None

@dataclass(frozen=True, slots=True)
class UnresolvedDDIPair:
    """Represents an interaction pair containing at least one unresolved participant."""
    participant_a: DDIParticipant
    participant_b: DDIParticipant
    category_severities: tuple[CategorySeverity, ...]

    @property
    def pair_key(self) -> tuple[str, str]:
        """Canonical tuple key ordered by DDInterID."""
        ida, idb = self.participant_a.ddinter_id, self.participant_b.ddinter_id
        return (ida, idb) if ida < idb else (idb, ida)

    @property
    def name_key(self) -> tuple[str, str]:
        """Canonical tuple key ordered by lowercased drug name."""
        na, nb = self.participant_a.drug_name.lower(), self.participant_b.drug_name.lower()
        return (na, nb) if na < nb else (nb, na)
```

---

## 4. Loader Architecture & Implementation Details

### 4.1 `loaders/concepts.py` Refactoring

```python
def load_brand_and_product_ref_concepts(
    brand_products_path: Path,
) -> tuple[dict[str, list[str]], dict[str, list[str]], int, int]:
    """Load brand_ref_concept and product_ref_concept supporting multi-substance formulations.
    
    Returns:
        (brand_ref_concept, product_ref_concept, total_homogeneous_brands, total_products)
    """
    brand_ref_concept: dict[str, list[str]] = {}
    product_ref_concept: dict[str, list[str]] = {}

    brand_in_sets: dict[str, set[frozenset[str]]] = {}
    brand_pin_sets: dict[str, set[frozenset[str]]] = {}

    seen_products: dict[str, set[str]] = {}
    seen_brands: dict[str, set[str]] = {}

    with open(brand_products_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            brand_name = row["name"].strip()
            product_name = row["product_name"].strip()
            
            in_cuis = frozenset(x["rx_cui"].strip() for x in parse_literal(row["ingredients"]))
            pin_cuis = frozenset(x["rx_cui"].strip() for x in parse_literal(row["precise_ingredients"]))

            brand_in_sets.setdefault(brand_name, set()).add(in_cuis)
            if pin_cuis:
                brand_pin_sets.setdefault(brand_name, set()).add(pin_cuis)

            # Adjustment 2: Every product added to all its constituent IN and PIN keys
            for in_cui in in_cuis:
                seen = seen_products.setdefault(in_cui, set())
                if product_name.lower() not in seen:
                    seen.add(product_name.lower())
                    product_ref_concept.setdefault(in_cui, []).append(product_name)

            for pin_cui in pin_cuis:
                seen = seen_products.setdefault(pin_cui, set())
                if product_name.lower() not in seen:
                    seen.add(product_name.lower())
                    product_ref_concept.setdefault(pin_cui, []).append(product_name)

    # Adjustment 1: Homogeneous brands (single & multi-substance)
    for brand_name, in_sets in brand_in_sets.items():
        if len(in_sets) == 1:
            for in_cui in next(iter(in_sets)):
                seen = seen_brands.setdefault(in_cui, set())
                if brand_name.lower() not in seen:
                    seen.add(brand_name.lower())
                    brand_ref_concept.setdefault(in_cui, []).append(brand_name)

    for brand_name, pin_sets in brand_pin_sets.items():
        if len(pin_sets) == 1:
            for pin_cui in next(iter(pin_sets)):
                seen = seen_brands.setdefault(pin_cui, set())
                if brand_name.lower() not in seen:
                    seen.add(brand_name.lower())
                    brand_ref_concept.setdefault(pin_cui, []).append(brand_name)

    return brand_ref_concept, product_ref_concept, len(brand_in_sets), len(seen_products)
```

### 4.2 `loaders/ddi.py` Refactoring

```python
@dataclass(frozen=True, slots=True)
class DDILoaderResult:
    ddi_loader: dict[tuple[str, str], list[CategorySeverity]]
    unresolved_ddi_loader: dict[tuple[str, str], UnresolvedDDIPair]
    total_raw_rows: int
    resolved_rows: int
    unresolved_rows: int
```

- When `rxcui_a` and `rxcui_b` are both present:
  - Add to `ddi_loader[(min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))]`.
- When either `rxcui_a is None` or `rxcui_b is None`:
  - Canonical key: `(min(id_a, id_b), max(id_a, id_b))` using `DDInterID`.
  - Add `CategorySeverity` to `unresolved_ddi_loader`.

### 4.3 `loaders/buffer.py` Integration

Update `KnowledgeBuffer` to encapsulate:
- `unresolved_ddi_loader: dict[tuple[str, str], UnresolvedDDIPair]`
- `unresolved_ddi_rows: int` (`38,137`)
- `unique_unresolved_pairs: int` (`26,780`)
- Update `KnowledgeBuffer.summary()` to include unresolved metrics.

---

## 5. Downstream Impact Analysis (Fetchers, Samplers & DDI-KG)

| Downstream Module | Impact Analysis & Architectural Guidance |
| :--- | :--- |
| **`pos_builder` (`PositiveDDIFetcher`)** | **Preserved Integrity:** Continues to operate strictly over resolved `ddi_loader` (`133,455` pairs). Ground-truth fact verification for retrieval evaluation requires canonical RxCUIs to prevent ambiguous evaluation matching. |
| **`neg_builder` (`NegativeDDIFetcher`)** | **No Regression:** `is_negative_pair(u, w)` continues to reject any pair in `ddi_loader` and `projected_root_ddi_pairs`. Unresolved rows cannot leak into negatives because `neg_builder` draws from in-vocabulary resolved substances where $u \in V_{\text{ddi}}$. |
| **`EntitySurfaceProfile` (Stages 3–4)** | **Enriched Surface Diversity:** Substances have broader brand and product coverage. However, for counterfactual single-drug queries (`Nodes B/C`), we should maintain a helper `is_single_ingredient_brand(brand)` so that query generators can prioritize 1-to-1 brand replacements (e.g. *Tylenol* for acetaminophen) when passenger ingredients must be avoided. |
| **`DDI-KG` Evaluation (New Capability)** | **New Testbed Unlocked:** `KnowledgeBuffer.unresolved_ddi_loader` provides a clean testbed of `26,780` unresolved interaction pairs with standardized `DDInterID`s and partial RxCUI mappings for knowledge-graph entity alignment tasks. |

---

## 6. Actionable Implementation Checklist

- [ ] **Phase 1: Domain Models (`src/evaluation_ddi_rag/models.py`)**
  - [ ] Add `DDIParticipant(ddinter_id, drug_name, rxcui)` frozen dataclass.
  - [ ] Add `UnresolvedDDIPair(participant_a, participant_b, category_severities)` frozen dataclass with `pair_key` and `name_key` helpers.
- [ ] **Phase 2: Concepts Loader (`src/evaluation_ddi_rag/loaders/concepts.py`)**
  - [ ] Update `load_brand_and_product_ref_concepts` to index multi-substance homogeneous brands under all constituent `in_cui` and `pin_cui` keys.
  - [ ] Update product loading to index every product row across all constituent `in_cui` and `pin_cui` keys without single-substance restriction.
- [ ] **Phase 3: DDI Loader (`src/evaluation_ddi_rag/loaders/ddi.py`)**
  - [ ] Update `load_ddi_dataset` to collect unresolved rows into `unresolved_ddi_loader: dict[tuple[str, str], UnresolvedDDIPair]`.
  - [ ] Retain exact `133,455` resolved pairs in `ddi_loader` and store `26,780` unresolved pairs in `unresolved_ddi_loader`.
- [ ] **Phase 4: Unified KnowledgeBuffer (`src/evaluation_ddi_rag/loaders/buffer.py`)**
  - [ ] Add `unresolved_ddi_loader` field to `KnowledgeBuffer`.
  - [ ] Update `summary()` to report `unresolved_ddi_rows` (`38,137`) and `unique_unresolved_ddi_pairs` (`26,780`).
- [ ] **Phase 5: CLI & Summary Report (`src/evaluation_ddi_rag/cli.py`)**
  - [ ] Update ASCII report table and JSON schema in `evaluation-ddi-rag summary` to display unresolved DDI statistics.
- [ ] **Phase 6: Test Suite Updates & Validation (`tests/`)**
  - [ ] Update `tests/test_stage1_loaders.py` to assert new brand/product counts and test `unresolved_ddi_loader`.
  - [ ] Verify full test suite passes with `uv run pytest -v`.
