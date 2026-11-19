# Implementation Plan & Engineering Checklist: Stage 1 (Loader) & Stage 2 (DDI Fetcher)

**Parent Issues:**
- Architecture & Dataset Generation Plan: [Issue #1](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/1)
- Stage-Level Development Roadmap: [Issue #2](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/2)

This issue tracks the granular Python engineering design and implementation checklist (`TODO`) for **Stage 1 (`Stage Loader / KnowledgeBuffer`)** and **Stage 2 (`DDI Fetcher: pos_builder & neg_builder`)**, including their shared foundation models (`config.py`, `models.py`).

---

## 1. Architecture & Data Flow (Stage 1 → Stage 2)

```mermaid
flowchart LR
    subgraph Env[".env Dataset Sources"]
        E_IN["RXNORM_INGREDIENTS<br/>(14,718 IN rows)"]
        E_PIN["RXNORM_PRECISE_INGREDIENT<br/>(3,659 PIN rows)"]
        E_SYN["RXNORM_INGREDIENT_SYNONYMS &<br/>RXNORM_PRECISE_INGREDIENT_SYNONYMS"]
        E_BP["RXNORM_BRAND_PRODUCTS<br/>(9,686 product rows)"]
        E_DDI["DDI_INTER_DATASET<br/>(8 files: code A–V, 222,383 rows)"]
    end

    subgraph Stage1["Stage 1: KnowledgeBuffer (src/evaluation_ddi_rag/loaders/)"]
        RES["rxcui_substance_resolver<br/>dict[str, str] (IN & PIN -> origin rxcui)"]
        SYN["synonym_ref_loader<br/>dict[str, str] (synonym -> origin rxcui)"]
        SUB["substance_loader (ingredient_loader)<br/>set[str] (18,377 IN + PIN rxcuis)"]
        PRE["precise_ref_concept<br/>dict[str, list[str]] (IN -> PIN names)"]
        BR["brand_ref_concept<br/>dict[str, list[str]] (4,034 IN & 1,204 PIN brands)"]
        PR["product_ref_concept<br/>dict[str, list[str]] (IN & PIN single-substance products)"]
        DDI["ddi_loader<br/>dict[tuple[str, str], list[CategorySeverity]]<br/>(133,455 pairs: IN–IN, IN–PIN, PIN–PIN)"]
    end

    subgraph Stage2["Stage 2: DDI Fetchers (src/evaluation_ddi_rag/fetchers/)"]
        POS["pos_builder (PositiveDDIFetcher)<br/>• Adjacency graph over 1,606 DDI nodes<br/>• Direct + IN–PIN family get_ddi(u, v)<br/>• EntitySurfaceProfile index"]
        NEG["neg_builder (NegativeDDIFetcher)<br/>• O(1) Family-Safe DDI Subtraction<br/>• 2-Hop Hard Negative Sampler (N=2)<br/>• Safe Regimen Triplet Sampler (N=3)"]
    end

    E_IN --> RES & SUB
    E_PIN --> RES & SUB & PRE
    E_SYN --> SYN
    E_BP --> BR & PR
    E_DDI --> DDI
    RES & SYN --> DDI

    DDI & PRE & BR & PR & SYN --> POS
    DDI & SUB & POS --> NEG
```

---

## 2. Python Data Contracts & Complexity Design

### 2.1 Core Types (`src/evaluation_ddi_rag/models.py`)

```python
from dataclasses import dataclass
from typing import Literal

SubstanceTTY = Literal["IN", "PIN"]
SeverityLevel = Literal["Major", "Moderate", "Minor", "Unknown"]
SourceCode = Literal["A", "B", "D", "H", "L", "P", "R", "V"]

@dataclass(frozen=True, slots=True)
class CategorySeverity:
    source_code: SourceCode
    category: str
    severity: SeverityLevel

@dataclass(frozen=True, slots=True)
class EntitySurfaceProfile:
    rxcui: str
    canonical_name: str
    tty: SubstanceTTY
    root_in_rxcui: str
    brands: tuple[str, ...]
    products: tuple[str, ...]
    precise_ingredients: tuple[str, ...]
    synonyms: tuple[str, ...]

    @property
    def has_non_canonical(self) -> bool:
        return bool(self.brands or self.products or self.precise_ingredients or self.synonyms)
```

### 2.2 $O(1)$ Family-Safe DDI Subtraction Optimization (`Stage 2`)
In `Stage 2`, `neg_builder` must verify that a candidate pair $(u, w)$ from `substance_loader` (`IN` $\cup$ `PIN`) satisfies both $\pi(u) \neq \pi(w)$ and:

$$
\forall x \in \mathcal{F}(u),\; \forall y \in \mathcal{F}(w) : (x, y) \notin E_{\text{ddi}}
$$

where $\pi(u)$ maps a `PIN` RxCUI to its parent `IN` RxCUI (`pin_to_in_rxcui.get(u, u)`) and $\mathcal{F}(u) = \lbrace x \in V_{\text{IN}} \cup V_{\text{PIN}} \mid \pi(x) = \pi(u) \rbrace$.

Instead of iterating over $\mathcal{F}(u) \times \mathcal{F}(w)$ on every candidate pair, we precompute the **projected root-ingredient edge set** $E_{\text{ddi}}^{\pi}$ once during fetcher initialization:

$$
E_{\text{ddi}}^{\pi} = \lbrace (\min(\pi(a), \pi(b)), \max(\pi(a), \pi(b))) \mid (a, b) \in E_{\text{ddi}} \rbrace
$$

Because $\exists (x, y) \in \mathcal{F}(u) \times \mathcal{F}(w)$ with $(x, y) \in E_{\text{ddi}}$ **if and only if** $(\min(\pi(u), \pi(w)), \max(\pi(u), \pi(w))) \in E_{\text{ddi}}^{\pi}$, `neg_builder.is_negative_pair(u, w)` executes in $O(1)$ **hash-table lookup time**:

```python
def is_negative_pair(self, u: str, w: str) -> bool:
    if u == w:
        return False
    root_u, root_w = self.root_in(u), self.root_in(w)
    if root_u == root_w:
        return False  # Prevents pairing an IN with its own PIN salt form
    root_key = (root_u, root_w) if root_u < root_w else (root_w, root_u)
    return root_key not in self.projected_root_ddi_pairs
```

---

## 3. Development Checklist (`TODO`)

### Phase 0: Prerequisite Configuration & Models (`config.py`, `models.py`)
- [x] **Task 0.1 — Environment & Dataset Path Configuration (`src/evaluation_ddi_rag/config.py`):**
  - [x] Implement `DatasetConfig.from_env()` reading `.env` variables with fallback defaults to `datasets/`:
    - `DDI_INTER_DATASET=datasets/ddinter2.0`
    - `RXNORM_INGREDIENTS=datasets/rxnorm/rx_norm_ingredients.csv`
    - `RXNORM_PRECISE_INGREDIENT=datasets/rxnorm/rx_norm_normalize_precise_ingredients.csv`
    - `RXNORM_INGREDIENT_SYNONYMS=datasets/rxnorm/rx_norm_ingredient_synonyms.csv`
    - `RXNORM_PRECISE_INGREDIENT_SYNONYMS=datasets/rxnorm/rx_norm_precise_ingredients_synonyms.csv`
    - `RXNORM_BRAND_PRODUCTS=datasets/rxnorm/rx_norm_brand_products.csv`
  - [x] Validate path existence on initialization and define `DDI_CATEGORY_MAP: dict[str, str]` for codes `A, B, D, H, L, P, R, V`.
- [x] **Task 0.2 — Core Dataclasses (`src/evaluation_ddi_rag/models.py`):**
  - [x] Define `CategorySeverity`, `EntitySurfaceProfile`, `EvalEntity`, `InteractionFact`, `RequiredInteraction`, and `EvalSampleRecord` with `@dataclass(frozen=True, slots=True)`.

---

### Stage 1: Stage Loader — In-Memory `KnowledgeBuffer` (`src/evaluation_ddi_rag/loaders/`)

- [x] **Task 1.1 — Substance Resolver, Synonym Loader & Substance Set (`src/evaluation_ddi_rag/loaders/resolver.py`):**
  - [x] **Load `RXNORM_INGREDIENTS` (`rx_norm_ingredients.csv`, `rx_cui,name`):**
    - [x] Add each `rx_cui` to `substance_loader: set[str]` (`14,718` `IN` RxCUIs).
    - [x] Populate `rxcui_to_name[rx_cui] = name`, `rxcui_to_tty[rx_cui] = "IN"`, and `rxcui_substance_resolver[name.lower()] = rx_cui`.
  - [x] **Load `RXNORM_PRECISE_INGREDIENT` (`rx_norm_normalize_precise_ingredients.csv`, `rxcui,rxcui_ingredient,name`):**
    - [x] Add each `rxcui` (`PIN`) to `substance_loader: set[str]` (`3,659` `PIN` RxCUIs → `18,377` total substances).
    - [x] Populate `rxcui_to_name[rxcui] = name`, `rxcui_to_tty[rxcui] = "PIN"`, `pin_to_in_rxcui[rxcui] = rxcui_ingredient`, and `in_to_pin_rxcuis[rxcui_ingredient].append(rxcui)`.
    - [x] Add `name.lower() -> rxcui` (origin `PIN` RxCUI) to `rxcui_substance_resolver` using `setdefault` so direct `IN` names take precedence.
  - [x] **Load `RXNORM_INGREDIENT_SYNONYMS` & `RXNORM_PRECISE_INGREDIENT_SYNONYMS` (`rxcui,name,aliases`):**
    - [x] Parse `aliases` list of dicts via `ast.literal_eval`.
    - [x] Map each `alias["name"].strip().lower() -> rxcui` (origin `IN` RxCUI for ingredient synonyms; origin `PIN` RxCUI for precise ingredient synonyms, with `IN` taking precedence).
    - [x] Build reverse surface-form lookup `synonym_ref_concept: dict[str, list[str]]` (`origin_rxcui -> list[alias_name]`), deduplicating case-insensitively and excluding aliases identical to the canonical name.

- [x] **Task 1.2 — Reference Concept Loaders (`src/evaluation_ddi_rag/loaders/concepts.py`):**
  - [x] **Implement `precise_ref_concept` (`dict[str, list[str]]`):**
    - [x] Map `rxcui_ingredient (IN) -> list[PIN name]` from `rx_norm_normalize_precise_ingredients.csv` (deduplicated, preserving order).
  - [x] **Implement `brand_ref_concept` (`dict[str, list[str]]`) for `IN` and `PIN` keys:**
    - [x] Parse `ingredients` (`IN`) and `precise_ingredients` (`PIN`) columns in `rx_norm_brand_products.csv` (`9,686` rows) via `ast.literal_eval`.
    - [x] Group rows by brand `name` and collect `in_sets: set[frozenset[str]]` and `pin_sets: set[frozenset[str]]`.
    - [x] **Single-`IN` Homogeneous Filter:** If `len(in_sets) == 1` and `len(next(iter(in_sets))) == 1`, register `brand_name` under `brand_ref_concept[in_rxcui]` (`4,034` unambiguous single-`IN` brands).
    - [x] **Single-`PIN` Homogeneous Filter:** If the brand qualifies as a single-`IN` brand AND `len(pin_sets) == 1` and `len(next(iter(pin_sets))) == 1`, register `brand_name` under `brand_ref_concept[pin_rxcui]` (`1,204` unambiguous single-`PIN` brands; excludes 2-drug combination brands like `Edarbyclor`).
  - [x] **Implement `product_ref_concept` (`dict[str, list[str]]`) for `IN` and `PIN` keys:**
    - [x] For every product row where `len(in_set) == 1`, append `product_name` to `product_ref_concept[in_rxcui]`, and if `len(pin_set) == 1`, also append `product_name` to `product_ref_concept[pin_rxcui]`.

- [x] **Task 1.3 — DDI Loader (`src/evaluation_ddi_rag/loaders/ddi.py`):**
  - [x] Iterate deterministically over `ddinter_downloads_code_{A,B,D,H,L,P,R,V}.csv` (`222,383` raw rows).
  - [x] For each row, resolve `Drug_A` and `Drug_B` via `rxcui_substance_resolver.get(name.lower()) or synonym_ref_loader.get(name.lower())`.
  - [x] Skip rows where either drug is unresolved or `rxcui_a == rxcui_b`.
  - [x] Construct canonical key `pair_key = (min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))` supporting `IN–IN`, `IN–PIN`, and `PIN–PIN` pairs.
  - [x] Append `CategorySeverity(source_code=code, category=DDI_CATEGORY_MAP[code], severity=row["Level"])` (explicitly preserving `"Major"`, `"Moderate"`, `"Minor"`, and `"Unknown"`), deduplicating per pair.

- [x] **Task 1.4 — Unified `KnowledgeBuffer` (`src/evaluation_ddi_rag/loaders/buffer.py`):**
  - [x] Encapsulate all 7 loader structures and helper maps inside `@dataclass(frozen=True) class KnowledgeBuffer` with factory classmethod `KnowledgeBuffer.from_config(config: DatasetConfig)`.
  - [x] Implement `KnowledgeBuffer.summary() -> dict[str, int]` reporting counts for `IN` substances (`14,718`), `PIN` substances (`3,659`), total substances (`18,377`), single-`IN` brands (`4,034`), single-`PIN` brands (`1,204`), resolved DDI rows (`184,246`), and unique DDI pairs (`133,455`: `129,310 IN–IN`, `4,121 IN–PIN`, `24 PIN–PIN`).

---

### Stage 2: DDI Fetcher — `pos_builder` & `neg_builder` (`src/evaluation_ddi_rag/fetchers/`)

- [x] **Task 2.1 — Positive DDI Fetcher (`pos_builder` in `src/evaluation_ddi_rag/fetchers/positive.py`):**
  - [x] Build undirected adjacency map `adj: dict[str, set[str]]` over all `133,455` pairs in `ddi_loader` (`1,606` active nodes: `1,554` `IN` and `52` `PIN`), keeping all severities including `"Unknown"`.
  - [x] Build `projected_root_ddi_pairs: set[tuple[str, str]]` mapping every edge $(u, v) \in E_{\text{ddi}}$ to its root `IN` pair $(\min(\pi(u), \pi(v)), \max(\pi(u), \pi(v)))$.
  - [x] Implement `get_ddi(u: str, v: str) -> list[CategorySeverity]`:
    - [x] Return exact match `ddi_loader[(min(u, v), max(u, v))]` if present.
    - [x] Otherwise, if $(\pi(u), \pi(v))$ is in `ddi_loader` and neither $u$ nor $v$ is a conflicting sibling `PIN` node in $V_{\text{ddi}}$, return `ddi_loader[(min(pi(u), pi(v)), max(pi(u), pi(v)))]`.
  - [x] Build `surface_profiles: dict[str, EntitySurfaceProfile]` for every $u \in V_{\text{ddi}}$:
    - [x] For `IN` nodes: gather `brand_ref_concept[u]`, `product_ref_concept[u]`, `precise_ref_concept[u]`, and `synonym_ref_concept[u]`.
    - [x] For `PIN` nodes: gather PIN-specific `brand_ref_concept[u]` (with safe fallback to `brand_ref_concept[pi(u)]` when $\pi(u)$ has no conflicting sibling `PIN` in $V_{\text{ddi}}$ as a separate DDI node), `product_ref_concept[u]`, and `synonym_ref_concept[u]`.
  - [x] Provide query helpers for downstream Stage 3 samplers:
    - [x] `get_pair_type(u: str, v: str) -> Literal["IN-IN", "IN-PIN", "PIN-PIN"]`
    - [x] `iter_edges(require_rich_surface: bool = False) -> list[tuple[str, str]]`
    - [x] `neighbors(u: str) -> set[str]` and `degree(u: str) -> int`

- [x] **Task 2.2 — Negative DDI Fetcher (`neg_builder` in `src/evaluation_ddi_rag/fetchers/negative.py`):**
  - [x] Initialize candidate substance pool from in-vocabulary DDI nodes $u \in V_{\text{ddi}}$ with $\deg(u) \ge 1$ (ordered deterministically by degree and RxCUI) as well as full `substance_loader` reference access.
  - [x] Implement $O(1)$ `is_negative_pair(u: str, w: str) -> bool`:
    - [x] Reject if `u == w` or `root_in(u) == root_in(w)` (prevents `IN`–`PIN` self-substance pairing).
    - [x] Reject if `(min(u, w), max(u, w)) in ddi_loader` or `(min(root_in(u), root_in(w)), max(root_in(u), root_in(w))) in projected_root_ddi_pairs` (prevents any `IN`/`PIN` family member interaction, including `"Unknown"` severity pairs, from leaking into negatives).
  - [x] Implement `sample_hard_negative_2hop_pairs(count: int, rng: random.Random, require_rich_surface: bool = True) -> list[tuple[str, str]]`:
    - [x] Sample anchor node $v \in V_{\text{ddi}}$ with $\deg(v) \ge 2$, choose distinct neighbors $u, w \in \text{adj}[v]$ satisfying `is_negative_pair(u, w) == True`, and deduplicate canonically sorted pairs `(min(u, w), max(u, w))`.
  - [x] Implement `sample_safe_triplets(count: int, rng: random.Random, require_rich_surface: bool = True) -> list[tuple[str, str, str]]`:
    - [x] Sample distinct high-degree candidates $(u, v, w)$ where all $\binom{3}{2} = 3$ pairs satisfy `is_negative_pair(...) == True`, deduplicating canonically sorted triplets.

---

### Verification & Unit Testing Checklist (`tests/`)

- [x] **Task 3.1 — Stage 1 Loader Unit Tests (`tests/test_stage1_loaders.py`):**
  - [x] Verify `len(buffer.substance_loader) == 18_377` (`14,718` `IN` + `3,659` `PIN`).
  - [x] Verify `len(buffer.ddi_loader) == 133_455` with exact breakdown: `129,310` `IN–IN`, `4,121` `IN–PIN`, and `24` `PIN–PIN`.
  - [x] Verify single-`IN` brands (`4,034`) include `Coumadin` (`11289`), `Prilosec` (`7646`), `Tylenol` (`161`), and `Advil` (`5640`), and single-`PIN` brands (`1,204`) include `Edarbi` (`1091642`) while excluding combination brand `Edarbyclor`.
  - [x] Verify `"Unknown"` severity interactions (e.g., `("161", "7646")` for `acetaminophen`–`omeprazole` in `code_A.csv`) are present in `buffer.ddi_loader` with `severity == "Unknown"`.
- [x] **Task 3.2 — Stage 2 Fetcher Unit Tests (`tests/test_stage2_fetchers.py`):**
  - [x] Verify `pos_builder.get_ddi("16681", "1000112")` returns the `IN–PIN` interaction between `acarbose` (`IN`) and `medroxyprogesterone acetate` (`PIN`).
  - [x] Verify `pos_builder.get_ddi("203345", "11289")` resolves `omeprazole magnesium` (`PIN: 203345`) + `warfarin` (`IN: 11289`) via parent `IN` `omeprazole` (`7646`).
  - [x] Verify `neg_builder.is_negative_pair("7646", "203345")` (`omeprazole` vs. `omeprazole magnesium`) is `False` (same root `IN`).
  - [x] Verify `neg_builder.is_negative_pair("203345", "11289")` (`omeprazole magnesium` vs. `warfarin`) is `False` (family member interacts).
  - [x] Verify `neg_builder.is_negative_pair("161", "7646")` (`acetaminophen` vs. `omeprazole`, which has `"Unknown"` severity in DDInter) is `False` (`"Unknown"` never treated as negative).
  - [x] Verify 100% of pairs and triplets returned by `sample_hard_negative_2hop_pairs` and `sample_safe_triplets` pass `is_negative_pair` in $< 1$ second.
