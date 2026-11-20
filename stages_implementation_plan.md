# Stage 3 Implementation Plan: Positive Retrieval Sampling Stages (`stage_1` – `stage_4`)

**Document Purpose:** Complete engineering specification, empirical dataset validation, module architecture, and test plan for implementing the four Stage 3 positive retrieval sampling stages (`one_interaction`, `chained_interaction`, `mixed_complexity`, `high_level`).  
**Author:** Senior AI Engineer & Senior Python Engineer  
**Target Repository:** `evaluation-ddi-rag`  
**Related Issues:**
- Master Architecture & Plan: [Issue #1](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/1)
- Strict `PIN` Ground-Truth Semantics: [Issue #5](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/5)
- Unified `DDIFetcher` Consolidation: [Issue #9](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/9)
- Decoupled `DDIFetcher` & Deferred `precise_ingredient`: [Issue #10](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/10)

> **Status:** Plan only — **no source code has been modified yet.**  
> **Phase 1 Scope Constraint:** `precise_ingredient` (`precise_ref_concept`) is **explicitly skipped** in `mixed_complexity` and `high_level` (deferred to Phase 2). Phase 1 surface substitution uses **single-ingredient `Brand`, single-ingredient `Product`, and `Synonym`** only.

---

## 1. Empirical Dataset Feasibility Audit (Phase 1 Constraints)

Before designing the samplers, we profiled the live `KnowledgeBuffer` (`18,377` substances, `133,455` pairs) and `DDIFetcher` (`1,606` active DDI participants) under Phase 1 constraints (zero `precise_ref_concept` usage):

| Metric | Live Count | Share | Architectural Implication |
| :--- | ---: | ---: | :--- |
| Active DDI participants | `1,606` | `100.0%` | All `1,554 IN` + `52 PIN` substances in DDInter 2.0 |
| Participants w/ single-ingredient `Brand` | `1,092` | `68.0%` | `2,446` lexically distinct single-ingredient brands (`99.3%` distinct from canonical name) |
| Participants w/ single-ingredient `Product` | `1,092` | `68.0%` | `5,245` single-ingredient products (excludes `85` multi-ingredient-only drugs) |
| Participants w/ `Synonym` | `1,356` | `84.4%` | `6,246` lexically distinct synonyms (`86.0%` distinct from canonical name) |
| **Safe 1-to-1 Phase-1 surface (`singleBrand \| singleProd \| syn`)** | **`1,540`** | **`95.9%`** | Nearly full vocabulary coverage without `precise_ingredient`! |
| **Lexically-distinct Phase-1 surface (`canonical_name not in form`)** | **`1,515`** | **`94.3%`** | Supports strict zero-leakage `stage_4` (`high_level`) counterfactual mirroring |
| Pairs where both drugs have Phase-1 surface | `127,892` | `95.8%` | Includes `3,392 / 4,121` `IN–PIN` and `19 / 24` `PIN–PIN` pairs |
| Pairs where both drugs have single-ingredient `Brand` | `79,803` | `59.8%` | Huge pool for `Brand`-heavy `stage_3` and `stage_4` |
| Pair severity distribution | `Moderate: 77,177` / `Unknown: 28,427` / `Major: 22,956` / `Minor: 4,895` | `100.0%` | Stratified sampling needed so `Moderate` doesn't drown out `Major` & `Minor` |
| 5,000 random 3-drug hub draws | `2,263` triangles / `2,726` verified open chains | — | Fast `O(1)` sampling with high acceptance rate (>99% combined yield) |

### Two Critical RAG-Evaluation Findings Caught by This Audit

1. **Multi-Ingredient Brand / Product Leakage Guard:**
   - `84` drugs have multi-ingredient homogeneous brands (e.g., `Edarbyclor` = `azilsartan + chlorthalidone`), and `85` drugs have multi-ingredient-only products (containing `" / "`, e.g., `"omeprazole 2 MG/ML / sodium bicarbonate 84 MG/ML Oral Suspension [Konvomep]"`).
   - Substituting a single drug with a multi-ingredient brand/product would silently inject an unlabelled second active ingredient into the query!
   - **Rule:** Phase 1 surface assignment restricts `Brand` via `buffer.is_single_ingredient_brand(brand)` and `Product` via `" / " not in product`.
2. **Canonical-Substring Leakage Guard for `stage_4` (`high_level`):**
   - **`99.4%` (`5,212 / 5,245`)** of single-ingredient RxNorm `Product` names literally contain the exact canonical ingredient name (e.g., `"omeprazole 20 MG Delayed Release Oral Capsule [Prilosec]"`).
   - In **`stage_3` (`mixed_complexity`)**, single-ingredient `Product` strings are great realistic prescription mentions alongside `Brand`, `Synonym`, and `Canonical`.
   - In **`stage_4` (`high_level` — lexical-collapse stress test)**, leaking `"omeprazole"` inside a product string would let `K0` BM25 match canonically and invalidate the experiment!
   - **Rule:** `stage_4` enforces **strict lexical non-overlap** (`canonical_name.lower() not in surface_form.lower()`), prioritizing lexically distinct single-ingredient `Brand` -> lexically distinct `Synonym` -> lexically distinct single-ingredient `Product` (covering `1,515 / 1,606` = `94.3%` of all DDI participants).

---

## 2. Module Architecture (`src/evaluation_ddi_rag/stages/`)

Aligned 1-to-1 with `Architecture Stage` and `Architecture Dependencies`:

```mermaid
flowchart LR
    subgraph INPUTS["Stage 1 & Stage 2 Dependencies"]
        FETCHER["DDIFetcher<br/>(ddi_loader + substance_loader)"]
        REF["KnowledgeBuffer REF<br/>(brand / product / synonym ONLY;<br/>precise_ref_concept UNUSED in Phase 1)"]
    end

    subgraph STAGES["src/evaluation_ddi_rag/stages/"]
        direction TB
        SA["surface_assigner.py<br/>(SurfaceAssigner — REF only)"]
        S1["one_interaction.py<br/>(stage_1: N=2 Canonical)"]
        S2["chained_interaction.py<br/>(stage_2: N=3/4 Canonical)"]
        S3["mixed_complexity.py<br/>(stage_3: Mirrors S1+S2 via base_group_id;<br/>Brand/Product/Synonym + Canonical;<br/>NO precise_ingredient)"]
        S4["high_level.py<br/>(stage_4: Mirrors S1+S2 via base_group_id;<br/>100% Lexically-Distinct Non-Canonical;<br/>NO precise_ingredient)"]
    end

    subgraph DOWNSTREAM["Next Pipeline Components (Separate Issues)"]
        COLL["Sampling Collector"]
        NL["Natural Query Generation"]
        ANS["Answer Generation"]
    end

    S1 & S2 --> FETCHER
    S1 & S2 -. "eligibility check" .-> SA
    S3 & S4 --> SA
    SA --> REF

    S1 --> S3
    S2 --> S3
    S1 --> S4
    S2 --> S4

    S1 & S2 & S3 & S4 --> COLL
    COLL --> NL
    COLL --> ANS
```

### Target File Layout

```text
src/evaluation_ddi_rag/stages/
├── __init__.py                 # Exports SamplingConfig, SampledGroup, SurfaceAssigner, Stage 1-4 samplers
├── models.py                   # SamplingConfig, SampledGroup, SamplingType, PairTopology DTOs
├── surface_assigner.py         # Stateless REF surface selector (Brand/Product/Synonym only; zero precise_ref_concept)
├── one_interaction.py          # stage_1: OneInteractionSampler
├── chained_interaction.py      # stage_2: ChainedInteractionSampler
├── mixed_complexity.py         # stage_3: MixedComplexitySampler (NO precise_ingredient)
└── high_level.py               # stage_4: HighLevelSampler (NO precise_ingredient)
```

---

## 3. Data Contracts (`stages/models.py`)

Keeping Stage 3 (`stages/`) strictly focused on **drug-group sampling, pair-topology verification, and surface-form assignment** (decoupled from `QueryGenerator` and `AnswerGenerator`):

```python
SamplingType = Literal[
    "one_interaction",
    "chained_interaction",
    "mixed_complexity",
    "high_level_full_brand_alias",
]

PairTopology = Literal["pair", "open_chain", "triangle", "chain_4"]


@dataclass(frozen=True, slots=True)
class SampledGroup:
    """Immutable intermediate output produced by Stage 3 samplers (stages 1-4)."""

    base_group_id: str
    sampling_type: SamplingType
    topology: PairTopology
    entities: tuple[EvalEntity, ...]
    interacting_pairs: tuple[tuple[str, str], ...]      # canonical sorted (rxcui_a, rxcui_b)
    non_interacting_pairs: tuple[tuple[str, str], ...]  # verified via ddi_fetcher.is_non_interacting_pair()


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Deterministic configuration for Stage 3 sampling construction."""

    seed: int = 42
    n_one_interaction: int = 100
    n_chained_open: int = 50
    n_chained_triangle: int = 50
    n_chained_4: int = 0
    severity_ratios: tuple[tuple[SeverityLevel, float], ...] = (
        ("Major", 0.35),
        ("Moderate", 0.35),
        ("Minor", 0.15),
        ("Unknown", 0.15),
    )
    min_pin_pair_ratio: float = 0.15
    max_entity_appearances: int = 10
    require_counterfactual_surface: bool = True
    max_attempts: int = 100_000
```

**Why Counterfactual `base_group_id` Linkage Matters:**
Every base drug set sampled in `stage_1` (`pair_0001`, ...) and `stage_2` (`chain_0001`, ...) is mirrored 1-to-1 into `stage_3` (`mixed_complexity`) and `stage_4` (`high_level_full_brand_alias`) with the **exact same `base_group_id`, `interacting_pairs`, and `non_interacting_pairs`**. This enables paired statistical comparison (e.g., McNemar's test / paired bootstrap on MRR and Recall@K) across `Canonical` vs. `Mixed` vs. `High-Level` on identical underlying DDI facts.

---

## 4. Detailed Stage-by-Stage Specifications

### 4.0 `SurfaceAssigner` (`stages/surface_assigner.py`)
Stateless helper over `KnowledgeBuffer` (`STAGES --> REF`). **Never touches `buffer.precise_ref_concept`.**

- `get_single_brands(rxcui, lexically_distinct=False) -> tuple[str, ...]`:
  Filters `buffer.brand_ref_concept.get(rxcui, ())` to `buffer.is_single_ingredient_brand(b)` (and `canonical_name.lower() not in b.lower()` if `lexically_distinct=True`).
- `get_single_products(rxcui, lexically_distinct=False) -> tuple[str, ...]`:
  Filters `buffer.product_ref_concept.get(rxcui, ())` to `" / " not in p` (single-ingredient only) and optional lexical non-overlap.
- `get_synonyms(rxcui, lexically_distinct=False) -> tuple[str, ...]`:
  Returns `buffer.synonym_ref_concept.get(rxcui, ())` with optional lexical non-overlap.
- `can_support_high_level(rxcui) -> bool`:
  Returns `True` iff `rxcui` has at least one **lexically distinct** single-ingredient `Brand`, `Synonym`, or `Product` (`1,515 / 1,606` participants).
- `assign_canonical(rxcui) -> EvalEntity`:
  `EvalEntity(canonical_name=name, rxcui=rxcui, surface_form=name, entity_type="Canonical")`.
- `assign_mixed_non_canonical(rxcui, rng, preferred_order=("Brand", "Product", "Synonym")) -> EvalEntity`:
  Assigns a single-ingredient `Brand`, single-ingredient `Product`, or `Synonym` (respecting preference order with deterministic fallback; **never `PreciseIngredient`**).
- `assign_high_level(rxcui, rng) -> EvalEntity`:
  Assigns a **strictly lexically distinct** (`canonical_name.lower() not in form.lower()`) surface form in priority order: single-ingredient `Brand` -> lexically distinct `Synonym` -> lexically distinct single-ingredient `Product`. Raises `ValueError` if ineligible (prevented upstream by `can_support_high_level`).

---

### 4.1 `stage_1`: `OneInteractionSampler` (`stages/one_interaction.py`)
- **Inputs:** `ddi_fetcher: DDIFetcher`, `surface_assigner: SurfaceAssigner`, `config: SamplingConfig`.
- **Sampling Algorithm (Deterministic, Stratified):**
  1. Fetch all canonical pairs via `ddi_fetcher.iter_ddi_pairs()`.
  2. If `config.require_counterfactual_surface=True`, retain pairs `(a, b)` where `surface_assigner.can_support_high_level(a)` and `surface_assigner.can_support_high_level(b)`.
  3. Partition candidate pairs into buckets by `(severity, is_pin_pair)` where `severity = ddi_fetcher.get_ddi(a, b)[0].severity` (empirically verified 0 multi-severity conflicts per pair!) and `is_pin_pair = (ddi_fetcher.get_pair_type(a, b) != "IN-IN")`.
  4. Compute per-severity target quotas from `config.severity_ratios` (summing to `config.n_one_interaction`) and reserve `ceil(config.n_one_interaction * config.min_pin_pair_ratio)` slots for `IN–PIN` / `PIN–PIN` pairs first, then fill remaining severity slots from `IN–IN` pairs.
  5. Within each bucket, shuffle deterministically with `rng` and draw pairs while enforcing:
     - Zero duplicate pairs.
     - `entity_counts[a] < config.max_entity_appearances` and `entity_counts[b] < config.max_entity_appearances` (relaxing cap only as a documented fallback if a small bucket cannot otherwise be filled).
  6. Emit `SampledGroup` objects with `base_group_id = f"pair_{idx:04d}"`, `sampling_type = "one_interaction"`, `topology = "pair"`, canonical `EvalEntity` objects sorted by `canonical_name`, `interacting_pairs = ((a, b),)`, `non_interacting_pairs = ()`.

---

### 4.2 `stage_2`: `ChainedInteractionSampler` (`stages/chained_interaction.py`)
- **Inputs:** `ddi_fetcher: DDIFetcher`, `surface_assigner: SurfaceAssigner`, `config: SamplingConfig`.
- **Candidate Pool:** Sorted participants `r` in `ddi_fetcher.ddi_participants` with `interaction_count(r) >= 2` (filtered by `can_support_high_level(r)` when `config.require_counterfactual_surface=True`).
- **Exact Topologies & Invariants:**
  1. **Open Chain (`N = 3`, `count = config.n_chained_open`, `topology = "open_chain"`):**
     - Draw anchor substance `B` from eligible hubs; draw 2 distinct partners `A, C` from sorted eligible `ddi_fetcher.get_interacting_partners(B)`.
     - Verify `len({root_in(A), root_in(B), root_in(C)}) == 3` (zero same-family substances in the same query).
     - Verify `ddi_fetcher.is_non_interacting_pair(A, C)` is **`True`** (strictly excludes Exclusion Zone pairs!).
     - Record `interacting_pairs = sorted([(A, B), (B, C)])` and `non_interacting_pairs = ((min(A, C), max(A, C)),)`.
  2. **Closed Triad / Triangle (`N = 3`, `count = config.n_chained_triangle`, `topology = "triangle"`):**
     - Same hub draw `(B; A, C)` with 3 distinct `root_in`s.
     - Verify `len(ddi_fetcher.get_ddi(A, C)) > 0`.
     - Record all 3 sorted `interacting_pairs` and `non_interacting_pairs = ()`.
  3. **Optional 4-Drug Chain (`N = 4`, `count = config.n_chained_4`, `topology = "chain_4"`):**
     - Extend a valid 3-drug chain `(A, B, C)` with an eligible partner `D` of `C` (4 distinct `root_in`s).
     - Classify all `6` pairwise combinations `(x, y)`: every pair MUST be either `len(get_ddi(x, y)) > 0` OR `is_non_interacting_pair(x, y) == True`. If ANY pair lands in the ambiguous Exclusion Zone, reject and redraw!
- **Complete Ground-Truth Partition Invariant (Enforced on Every Group):**
  ```text
  len(interacting_pairs) + len(non_interacting_pairs) == N * (N - 1) // 2
  ```
- **Deduplication & Diversity:** Deduplicate by `tuple(sorted(rxcuis))`, enforce `max_entity_appearances`, and emit `SampledGroup` objects with `base_group_id = f"chain_{idx:04d}"`, `sampling_type = "chained_interaction"`, and all entities assigned `"Canonical"`.

---

### 4.3 `stage_3`: `MixedComplexitySampler` (`stages/mixed_complexity.py`) — **NO `precise_ingredient`**
- **Inputs:** `base_groups: Sequence[SampledGroup]` (from `stage_1` and `stage_2`), `surface_assigner: SurfaceAssigner`, `config: SamplingConfig`.
- **Explicit Phase 1 Rule:** **Skip `precise_ingredient` completely.** Only `Canonical`, single-ingredient `Brand`, single-ingredient `Product`, and `Synonym` are permitted.
- **Role Assignment Rules:**
  - **`N = 2` (`pair`):**
    - Deterministically pick `1` slot -> **`Canonical`**.
    - Other `1` slot -> **Non-Canonical**, cycling/balancing preferences across `("Brand", "Product", "Synonym")` so all three Phase 1 surface types are represented evenly.
  - **`N = 3` (`open_chain` / `triangle`):**
    - Pick `1` slot -> **`Canonical`**.
    - Pick `1` slot -> **Single-ingredient `Brand`** (preferring an entity that has a single-ingredient brand; falls back to `Synonym` -> `Product` if none does).
    - Remaining `1` slot -> **`Product` or `Synonym`** (alternating/balancing `Product` vs. `Synonym` across samples; falls back to `Brand` if needed).
  - **`N = 4` (`chain_4`):**
    - Assign `1 Canonical` + `1 Brand` + `1 Product` + `1 Synonym` (with graceful fallback within Phase 1 non-canonical types while keeping `1 Canonical`).
- **Guaranteed Invariants:**
  - `base_group_id`, `topology`, `interacting_pairs`, and `non_interacting_pairs` are preserved identically from the source group.
  - Every `SampledGroup` has `≥ 1` `"Canonical"` entity AND `≥ 1` non-canonical entity (`entity_type in {"Brand", "Product", "Synonym"}`).
  - **Zero** entities ever have `entity_type == "PreciseIngredient"`.

---

### 4.4 `stage_4`: `HighLevelSampler` (`stages/high_level.py`) — **NO `precise_ingredient`**
- **Inputs:** `base_groups: Sequence[SampledGroup]` (from `stage_1` and `stage_2`), `surface_assigner: SurfaceAssigner`, `config: SamplingConfig`.
- **Explicit Phase 1 Rule:** **100% Non-Canonical & Lexically Distinct**, using single-ingredient `Brand`, `Synonym`, and lexically distinct `Product` only (**zero `Canonical`, zero `PreciseIngredient`**).
- **Assignment Rule:**
  - For every entity in each mirrored `base_group`: call `surface_assigner.assign_high_level(rxcui, rng)`:
    1. Prefer **lexically distinct single-ingredient `Brand`** (`canonical_name.lower() not in brand.lower()`).
    2. Else **lexically distinct `Synonym`** (`canonical_name.lower() not in syn.lower()`).
    3. Else **lexically distinct single-ingredient `Product`**.
- **Guaranteed Invariants:**
  - `base_group_id`, `topology`, `interacting_pairs`, and `non_interacting_pairs` preserved identically.
  - **Zero** `"Canonical"` entities and **zero** `"PreciseIngredient"` entities.
  - Every entity satisfies `entity.canonical_name.lower() not in entity.surface_form.lower()` (true `K0` lexical-collapse stress test).

---

## 5. Verification & Test Plan (`tests/test_stage3_stages.py`)

1. **Determinism Test:** Running all 4 stages twice with `SamplingConfig(seed=42)` yields identical `SampledGroup` lists.
2. **`stage_1` (`OneInteractionSampler`) Tests:**
   - Exact count returned, zero duplicate pairs, every pair has non-empty `ddi_fetcher.get_ddi()`.
   - All 4 severities (`Major`, `Moderate`, `Minor`, `Unknown`) and `IN–PIN` pairs are represented according to quotas.
   - All entities have `entity_type == "Canonical"`.
3. **`stage_2` (`ChainedInteractionSampler`) Tests:**
   - Open chains have `len(interacting_pairs) == 2` and `len(non_interacting_pairs) == 1` verified via `ddi_fetcher.is_non_interacting_pair()`.
   - Triangles have `len(interacting_pairs) == 3` and `len(non_interacting_pairs) == 0`.
   - Complete pairwise partition invariant holds (`len(interacting) + len(non_interacting) == N*(N-1)//2`), all `root_in`s distinct, zero Exclusion Zone leakage.
4. **`stage_3` (`MixedComplexitySampler`) Tests:**
   - Exact 1-to-1 `base_group_id` and ground-truth pair match against `stage_1` + `stage_2`.
   - Every group has `≥ 1 Canonical` AND `≥ 1` of `{"Brand", "Product", "Synonym"}`.
   - **Zero** `"PreciseIngredient"` entity types anywhere.
   - Every `"Brand"` satisfies `knowledge_buffer.is_single_ingredient_brand(form)` and every `"Product"` has `" / " not in form`.
5. **`stage_4` (`HighLevelSampler`) Tests:**
   - Exact 1-to-1 `base_group_id` and ground-truth pair match against `stage_1` + `stage_2`.
   - **Zero** `"Canonical"` and **zero** `"PreciseIngredient"` entity types.
   - Strict lexical non-overlap: `entity.canonical_name.lower() not in entity.surface_form.lower()` for 100% of entities.
   - Every `"Brand"` is single-ingredient and every `"Product"` is single-ingredient.
6. **Phase-1 `precise_ref_concept` Non-Usage Guard:**
   - Confirm zero references to `precise_ref_concept` inside `src/evaluation_ddi_rag/stages/`.

---

## 6. Actionable Implementation Checklist

- [ ] **Step 1:** Create `src/evaluation_ddi_rag/stages/models.py` (`SamplingConfig`, `SampledGroup`, `SamplingType`, `PairTopology`).
- [ ] **Step 2:** Create `src/evaluation_ddi_rag/stages/surface_assigner.py` (`SurfaceAssigner` using single-ingredient `Brand`, single-ingredient `Product`, and `Synonym` only — zero `precise_ref_concept` usage).
- [ ] **Step 3:** Create `src/evaluation_ddi_rag/stages/one_interaction.py` (`OneInteractionSampler` — `stage_1`).
- [ ] **Step 4:** Create `src/evaluation_ddi_rag/stages/chained_interaction.py` (`ChainedInteractionSampler` — `stage_2`).
- [ ] **Step 5:** Create `src/evaluation_ddi_rag/stages/mixed_complexity.py` (`MixedComplexitySampler` — `stage_3`, skipping `precise_ingredient`).
- [ ] **Step 6:** Create `src/evaluation_ddi_rag/stages/high_level.py` (`HighLevelSampler` — `stage_4`, 100% lexically distinct non-canonical, skipping `precise_ingredient`).
- [ ] **Step 7:** Create `src/evaluation_ddi_rag/stages/__init__.py` with clean public exports.
- [ ] **Step 8:** Create `tests/test_stage3_stages.py` covering all invariants, counterfactual mirroring, single-ingredient safety, lexical distinctness, and determinism, and verify `uv run pytest -v` passes 100%.
