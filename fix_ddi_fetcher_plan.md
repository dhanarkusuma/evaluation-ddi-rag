# Refactor & Fix Plan: Decouple `DDIFetcher` from `REF`, Defer `precise_ingredient` Substitution to Phase 2, & Fix Mutability/Memory Leaks

**Document Purpose:** Concrete engineering plan to fix the architectural, `precise_ingredient` scope, mutability, code-duplication, and memory-duplication defects identified during the audit of `DDIFetcher` (`analyze_ddi_fetcher.md`).  
**Author:** Senior Python Engineer  
**Target Repository:** `evaluation-ddi-rag`  
**Related Issues:**
- Architecture & Plan: [Issue #1](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/1)
- Strict `PIN` Ground-Truth Semantics: [Issue #5](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/5)
- Unified `DDIFetcher` Consolidation: [Issue #9](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/9)

> **Status:** Revised plan — no source code modified yet.

---

## 1. Catalog of Defects to Fix

Auditing `src/evaluation_ddi_rag/fetchers/ddi_fetcher.py`, `src/evaluation_ddi_rag/models.py`, and `src/evaluation_ddi_rag/loaders/buffer.py` uncovered **6 concrete defects**:

| # | Severity | Defect | Location | Impact |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **High (Architecture)** | **Layer violation: `DDIFetcher` coupled to `REF` concepts** | `ddi_fetcher.py:24, 71-112, 221-240, 250-286` | Violates `Architecture Dependencies` (`fetcher --> substance`, `fetcher --> ddi`; `STAGES --> REF`). Stage 2 secretly pulls `brand_ref_concept`, `product_ref_concept`, `precise_ref_concept`, and `synonym_ref_concept`. |
| **2** | **High (Scope / Data Safety)** | **Premature `precise_ingredient` surface mixing & `EntitySurfaceProfile.precise_ingredients` complexity** | `models.py:87, 92`, `ddi_fetcher.py:85-94, 262-275` | Using `precise_ref_concept` for `IN -> PIN` surface substitution in Phase 1 introduces clinical-equivalence edge cases (`trastuzumab` -> `ado-trastuzumab emtansine`, `hydrocortisone` -> `hydrocortisone butyrate`) while adding only `1.62%` surface coverage (`26 / 1,606` participants). `precise_ref_concept` should remain **pure, untouched RxNorm data** in Stage 1 for Phase 2, with **zero usage** in Phase 1 surface substitution or `EntitySurfaceProfile`. |
| **3** | **Medium (Maintainability)** | **30+ lines of copy-pasted surface-profile assembly** | `ddi_fetcher.py:71-112` vs. `250-286` | `from_buffer()` and `get_surface_profile()` duplicate the exact same `EntitySurfaceProfile` construction logic (eager cache for `1,606` participants vs. lazy fallback for `16,771` non-participants). |
| **4** | **High (Correctness)** | **Mutability leaks in `@dataclass(frozen=True)` classes** | `loaders/buffer.py:24-29`, `ddi_fetcher.py:23, 242-244` | `KnowledgeBuffer` exposes mutable `list[str]` in `*_ref_concept`, and `DDIFetcher.get_interacting_partners()` returns its raw internal mutable `set[str]` directly. Any caller calling `.add()` / `.pop()` silently corrupts internal lookup tables. |
| **5** | **Medium (Memory / Perf)** | **97% redundant memory duplication in `potential_positive_root_pairs`** | `ddi_fetcher.py:26, 64-69` | Stores `133,235` root-projected tuples (**11.38 MB**, `122.5 ms`), even though `129,310` (**97.0%**) are exact `IN-IN` keys already indexed in `buffer.ddi_loader`. Only **`3,925` delta pairs (`342.9 KB`)** are actually needed! |
| **6** | **Low (API Hygiene / Perf)** | **Leftover negative-sampling properties & `O(N log N)` re-sorting per access** | `ddi_fetcher.py:151-165, 325` | `candidate_pool` and `pure_negative_pool` are leftover `NegativeDDIFetcher` concepts that re-sort `1,606` and `16,771` items on **every single property read**. `is_negative_pair` alias also lingers after consolidation. |

---

## 2. Target Clean Architecture (1-to-1 Alignment)

```mermaid
flowchart LR
    subgraph STAGE1["Stage 1: KnowledgeBuffer (Pure Immutable Loaders)"]
        DDI["ddi_loader<br/>(133,455 canonical pairs)"]
        SUB["substance_loader<br/>(18,377 IN + PIN RxCUIs)"]
        REF["Pure Immutable REF (dict[str, tuple[str, ...]])<br/>────────────────────<br/>• brand_ref_concept (active Phase 1)<br/>• product_ref_concept (active Phase 1)<br/>• synonym_ref_concept (active Phase 1)<br/>• precise_ref_concept (pure RxNorm, reserved for Phase 2)"]
    end

    subgraph STAGE2["Stage 2: Pure DDI Fetcher"]
        FETCHER["DDIFetcher (fetchers/ddi_fetcher.py)<br/>────────────────────<br/>• partner_lookup: dict[str, frozenset[str]]<br/>• ddi_participants: frozenset[str]<br/>• pin_projected_root_pairs: frozenset (3,925)<br/>• potential_positive_parent_ins: frozenset (50)<br/>• ZERO REF coupling!"]
    end

    subgraph STAGE3["Stage 3: Positive Retrieval Samplers (Phase 1)"]
        STAGES["stage_1 .. stage_4<br/>(Brand / Product / Synonym only;<br/>precise_ingredient deferred to Phase 2)"]
        SURF["KnowledgeBuffer.get_surface_profile()<br/>(zero-copy on-demand DTO over REF)"]
    end

    FETCHER --> DDI
    FETCHER --> SUB

    STAGES --> FETCHER
    STAGES --> SURF
    SURF --> REF
```

---

## 3. Detailed Fix Specifications

### Fix 1: Keep `precise_ref_concept` Pure & Untouched in Stage 1 + Immutable `tuple[str, ...]` (`loaders/buffer.py`)

In `KnowledgeBuffer` (`src/evaluation_ddi_rag/loaders/buffer.py`):

1. **Preserve `precise_ref_concept` as pure, untouched RxNorm data** (`IN rxcui -> all PIN names` from `RXNORM_PRECISE_INGREDIENT`, zero coupling to `ddi_loader`) so it remains ready for Phase 2.
2. **Remove all Phase 1 usage of `precise_ref_concept`** for surface-form mixing (`stage_3` Mixed Complexity) and high-level substitution (`stage_4` High-Level Sampling).
   - Empirical coverage check: `brand_ref_concept` + `product_ref_concept` + `synonym_ref_concept` already cover **`1,552 / 1,606` (`96.64%`)** of all DDI participants (vs. `98.26%` with `precise_ref_concept` — only `26` drugs rely exclusively on `PIN` aliases).
   - Native `IN–PIN` (`4,121` pairs) and `PIN–PIN` (`24` pairs) DDInter entries remain fully supported under their own canonical, brand, product, and synonym forms.
3. Convert `brand_ref_concept`, `product_ref_concept`, `precise_ref_concept`, `synonym_ref_concept`, and `in_to_pin_rxcuis` in `KnowledgeBuffer` from `dict[str, list[str]]` to **`dict[str, tuple[str, ...]]`** for true immutability and zero-copy reads.

### Fix 2: Remove `precise_ingredients` from `EntitySurfaceProfile` (`models.py`)

In `src/evaluation_ddi_rag/models.py`:

```python
@dataclass(frozen=True, slots=True)
class EntitySurfaceProfile:
    rxcui: str
    canonical_name: str
    tty: SubstanceTTY
    root_in_rxcui: str
    brands: tuple[str, ...]
    products: tuple[str, ...]
    synonyms: tuple[str, ...]

    @property
    def has_non_canonical(self) -> bool:
        return bool(self.brands or self.products or self.synonyms)
```

### Fix 3: Zero-Copy On-Demand `get_surface_profile()` on `KnowledgeBuffer` (`loaders/buffer.py`)

Move surface-profile resolution out of Stage 2 (`DDIFetcher`) into a zero-copy, on-demand helper on `KnowledgeBuffer` (consumed by Stage 3 via `STAGES --> REF`), using **only** `brands`, `products`, and `synonyms` (no `precise_ref_concept` usage, no pre-cached dict, no duplicated assembly code):

```python
def get_surface_profile(self, rxcui: str) -> EntitySurfaceProfile:
    """Return an immutable EntitySurfaceProfile directly from REF tables (zero-copy).

    Uses brand_ref_concept, product_ref_concept, and synonym_ref_concept only.
    precise_ref_concept is intentionally excluded in Phase 1 (deferred to Phase 2).
    """
    concept = self.rxcui_to_substance_concept.get(rxcui)
    tty = concept.tty if concept is not None else "IN"
    canonical_name = concept.name if concept is not None else ""
    root_cui = self.pin_to_in_rxcui.get(rxcui, rxcui)
    return EntitySurfaceProfile(
        rxcui=rxcui,
        canonical_name=canonical_name,
        tty=tty,
        root_in_rxcui=root_cui,
        brands=self.brand_ref_concept.get(rxcui, ()),
        products=self.product_ref_concept.get(rxcui, ()),
        synonyms=self.synonym_ref_concept.get(rxcui, ()),
    )

def has_non_canonical_surface(self, rxcui: str) -> bool:
    """Return True iff rxcui has at least one Brand, Product, or Synonym surface form."""
    return bool(
        self.brand_ref_concept.get(rxcui)
        or self.product_ref_concept.get(rxcui)
        or self.synonym_ref_concept.get(rxcui)
    )
```

### Fix 4: Make `DDIFetcher` Strictly Pure (`ddi_loader` + `substance_loader` Only) & Truly Immutable (`fetchers/ddi_fetcher.py`)

1. **Remove `REF` coupling from `DDIFetcher`:**
   - Remove field `surface_profiles: dict[str, EntitySurfaceProfile]`.
   - Remove method `get_surface_profile(rxcui)`.
   - Simplify `iter_ddi_pairs() -> list[tuple[str, str]]` (remove `require_rich_surface: bool` parameter; surface filtering belongs in Stage 3 via `REF`).
2. **Eliminate mutability leak in `partner_lookup`:**
   - Change `partner_lookup` type from `dict[str, set[str]]` to **`dict[str, frozenset[str]]`**.
   - Return `frozenset[str]` (default `frozenset()`) from `get_interacting_partners(rxcui)`.
   - **Bonus:** Verified to save **2.62 MB** (`15,279.3 KB` -> `12,598.0 KB`) in CPython because `frozenset` avoids mutable set over-allocation overhead.

### Fix 5: Replace `potential_positive_root_pairs` (`11.38 MB`) with `pin_projected_root_pairs` (`342.9 KB`)

Currently, `potential_positive_root_pairs` stores all `133,235` root-projected pairs, `97.0%` of which are exact `IN-IN` keys already present in `buffer.ddi_loader`.

- **Build only the `PIN`-projected delta (`3,925` pairs):**
  ```python
  pin_projected_root_pairs = frozenset(
      (min(root_a, root_b), max(root_a, root_b))
      for rxcui_a, rxcui_b in buffer.ddi_loader.keys()
      if ((root_a := _root_in(rxcui_a)) != rxcui_a or (root_b := _root_in(rxcui_b)) != rxcui_b)
      and root_a != root_b
      and (min(root_a, root_b), max(root_a, root_b)) not in buffer.ddi_loader
  )
  ```
- **In `is_non_interacting_pair(rxcui_a, rxcui_b)`:**
  ```python
  root_key = (min(root_a, root_b), max(root_a, root_b))
  if root_key in self.buffer.ddi_loader or root_key in self.pin_projected_root_pairs:
      return False
  ```
- **Mathematical Equivalence (Empirically Verified 100% Identical):**
  Because `root_a` and `root_b` are always base `IN` RxCUIs, `root_key` is always an `IN-IN` pair. Every `IN-IN` key in `ddi_loader` maps to itself under `root_in()`, and every `IN-PIN` / `PIN-PIN` projected root pair not already in `ddi_loader` is captured in `pin_projected_root_pairs`.
  ```text
  in_in_ddi_keys ∪ pin_projected_root_pairs == potential_positive_root_pairs  (exact 133,235 == 133,235)
  ```
- **Measured Savings:** Cuts memory from **`11,382.5 KB` -> `342.9 KB`** (**-97.0%**, saving **11.04 MB**) and cuts initialization time from **`122.5 ms` -> `< 15 ms`**.

### Fix 6: Remove Legacy Negative-Sampling Properties & Aliases from `DDIFetcher`

- Remove `@property def candidate_pool` and `@property def pure_negative_pool` (leftover `NegativeDDIFetcher` concepts that ran `O(N log N)` `sorted()` on every property read).
- Remove `is_negative_pair = is_non_interacting_pair` alias (standardize strictly on `is_non_interacting_pair`).
- Retain clean `O(1)` / lightweight vocabulary methods:
  - `ddi_participants: frozenset[str]`
  - `get_participant_substances() -> frozenset[str]`
  - `get_non_participant_substances() -> frozenset[str]`
  - `is_in_vocabulary(rxcui: str) -> bool`
  - `is_ddi_participant(rxcui: str) -> bool`

---

## 4. Measured Impact Summary (Before vs. After)

| Metric | Before (Current `DDIFetcher`) | After (Refactored) | Delta |
| :--- | ---: | ---: | ---: |
| `DDIFetcher` incremental RAM | `26.68 MB` | `~13.0 MB` | **-51.3% (-13.7 MB)** |
| ├─ `partner_lookup` | `15.33 MB` (mutable `set`) | `12.60 MB` (`frozenset`) | **-2.73 MB** + immutable |
| ├─ Root-pair exclusion index | `11.38 MB` (`133,235` pairs) | `0.34 MB` (`3,925` delta pairs) | **-11.04 MB (-97.0%)** |
| └─ `surface_profiles` cache | `0.54 MB` (`1,606` entries) | `0.00 MB` (removed from Stage 2) | **-0.54 MB (-100%)** |
| `DDIFetcher` dependency on `REF` | Coupled (4 `REF` dicts) | **Zero (pure `ddi` + `substance`)** | Matches architecture diagram |
| `precise_ref_concept` purity | Filtered copy in Stage 2 vs. raw in Stage 1 | **100% pure untouched RxNorm (unused in Phase 1)** | Ready for Phase 2 |
| `EntitySurfaceProfile` fields | Includes `precise_ingredients` | **`brands`, `products`, `synonyms` only** | Clean Phase 1 scope (`96.64%` coverage) |
| Duplicated profile assembly lines | 30+ lines duplicated | **0 lines duplicated** | Single zero-copy helper |

---

## 5. Verification & Test Migration Plan

1. **Stage 1 & Model Tests (`tests/test_stage1_loaders.py`):**
   - Verify `knowledge_buffer.precise_ref_concept` remains intact and untouched (`2,480` keys, pure RxNorm `IN -> tuple[PIN names]`).
   - Verify `brand_ref_concept`, `product_ref_concept`, `precise_ref_concept`, `synonym_ref_concept`, and `in_to_pin_rxcuis` store immutable `tuple[str, ...]` values.
   - Verify `EntitySurfaceProfile` has no `precise_ingredients` field (`not hasattr(profile, "precise_ingredients")`).
   - Verify `knowledge_buffer.get_surface_profile(rxcui)` preserves `canonical_name`, `tty`, and `PIN` brand isolation (`2468230` does NOT inherit parent-`IN` `"Mnexspike"`).
2. **Stage 2 Tests (`tests/test_stage2_fetchers.py`):**
   - Verify `DDIFetcher` has zero `surface_profiles`, `get_surface_profile`, `candidate_pool`, `pure_negative_pool`, or `is_negative_pair` attributes.
   - Verify `DDIFetcher.get_interacting_partners("11289")` returns an immutable `frozenset[str]`.
   - Verify `len(ddi_fetcher.pin_projected_root_pairs) == 3_925` and 100% of existing `is_non_interacting_pair()` regression tests (same-root, family-member, `"Unknown"` severity, Three-Zone exclusion, sibling `PIN` shadow, downward `PIN` shadow, Strategy N2) pass identically.
   - Verify `iter_ddi_pairs()` returns all `133,455` canonical pairs cleanly.
3. **Full Suite Validation:**
   - Run `uv run pytest -v` and confirm 100% pass rate across all Stage 1, Stage 2, and CLI tests.

---

## 6. Actionable Implementation Checklist

- [ ] **Phase 1: Pure Immutable `KnowledgeBuffer` & Clean `EntitySurfaceProfile`**
  - [ ] Remove `precise_ingredients` from `EntitySurfaceProfile` in `src/evaluation_ddi_rag/models.py` (update `has_non_canonical` to check `brands`, `products`, `synonyms` only).
  - [ ] Keep `precise_ref_concept` untouched in `KnowledgeBuffer` (pure RxNorm, reserved for Phase 2) with zero Phase 1 usage.
  - [ ] Store `brand_ref_concept`, `product_ref_concept`, `precise_ref_concept`, `synonym_ref_concept`, and `in_to_pin_rxcuis` as `dict[str, tuple[str, ...]]` in `src/evaluation_ddi_rag/loaders/buffer.py`.
  - [ ] Add zero-copy `get_surface_profile(rxcui)` and `has_non_canonical_surface(rxcui)` helpers on `KnowledgeBuffer` (using `brands`, `products`, `synonyms` only).
- [ ] **Phase 2: Pure, Immutable `DDIFetcher` (`fetchers/ddi_fetcher.py`)**
  - [ ] Remove `surface_profiles`, `get_surface_profile()`, and `require_rich_surface` from `DDIFetcher`.
  - [ ] Convert `partner_lookup` to `dict[str, frozenset[str]]` and return `frozenset[str]` from `get_interacting_partners()`.
  - [ ] Replace `potential_positive_root_pairs` (`133,235`) with `pin_projected_root_pairs` (`3,925`) and update `is_non_interacting_pair()`.
  - [ ] Remove legacy `candidate_pool`, `pure_negative_pool`, and `is_negative_pair` alias.
- [ ] **Phase 3: Test Suite Update & Verification**
  - [ ] Move surface-profile assertions (without `precise_ingredients`) to `tests/test_stage1_loaders.py` and verify `precise_ref_concept` remains untouched pure RxNorm.
  - [ ] Update `tests/test_stage2_fetchers.py` for pure `DDIFetcher` API, `frozenset` immutability, and `pin_projected_root_pairs` equivalence.
  - [ ] Run `uv run pytest -v` and verify 100% pass rate.
