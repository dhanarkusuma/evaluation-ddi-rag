# Stage 3 Refactor Plan: Independent Stage Sampling, `N > 2` Multi-Drug Sub-Stages, & Clean Layer Decoupling (Option B)

**Document Purpose:** Complete engineering specification, empirical feasibility validation, API redesign, shared topology-sampling extraction, and test migration plan to refactor `src/evaluation_ddi_rag/stages/` into **Option B: Independent Stage Sampling** with explicit **`N > 2` multi-drug sub-stages across every stage**, based on `stages-validation.md`.  
**Author:** Senior AI Engineer & Senior Python Engineer  
**Target Repository:** `evaluation-ddi-rag`  
**Related Issues:**
- Master Architecture & Plan: [Issue #1](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/1)
- Strict `PIN` Ground-Truth Semantics: [Issue #5](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/5)
- Unified `DDIFetcher` Consolidation: [Issue #9](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/9)
- Decoupled `DDIFetcher` & Deferred `precise_ingredient`: [Issue #10](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/10)
- Initial Stage 3 Implementation: [Issue #11](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/11)

> **Status:** Plan only — **no source code or test files have been modified yet.**  
> **Phase 1 Scope Constraint Preserved:** `precise_ingredient` (`precise_ref_concept`) remains **strictly unused** in Phase 1 (zero references inside `src/evaluation_ddi_rag/stages/`). Phase 1 non-canonical surface substitution uses single-ingredient `Brand`, single-ingredient `Product`, and `Synonym` only.

---

## 1. Executive Summary & Architectural Goals

In the initial Stage 3 implementation ([Issue #11](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/11)), `stage_3` (`MixedComplexitySampler`) and `stage_4` (`HighLevelSampler`) were built as pure surface-form rewriters of `base_groups` emitted by `stage_1` (`OneInteractionSampler`) and `stage_2` (`ChainedInteractionSampler`). That introduced three defects audited in `stages-validation.md`:

1. **Layer Leakage into Canonical Samplers:** `stage_1` and `stage_2` emit 100% `"Canonical"` entities derived solely from `ddi_loader` + `rxcui_to_substance_concept`, yet depended on `SurfaceAssigner` (`REF`: `brand_ref_concept`, `product_ref_concept`, `synonym_ref_concept`).
2. **Unnecessary Coverage Loss in Canonical Stages:** Pre-filtering `stage_1` and `stage_2` by Stage 4's lexical non-overlap check excluded **`91` DDI substances** (`85 IN` + `6 PIN`, e.g., `saquinavir`, `fosnetupitant`, `enfortumab vedotin`, `indacaterol`) and **`9,465` valid `ddi_loader` pairs (`7.09%`)**—including **`20.7%` of all `IN–PIN` pairs** (`854 / 4,121`) and **`29.2%` of all `PIN–PIN` pairs** (`7 / 24`).
3. **Missing Multi-Drug (`N > 2`) Sub-Stages Across Every Stage:** Real-world polypharmacy queries frequently contain $N > 2$ drugs even when only **one** pair interacts (testing **Precision@K** and **hard distractor resistance** in `stage_1`, `stage_3`, and `stage_4`), and deeper multi-drug chains ($N \ge 4$) should be parameterized cleanly in `SamplingConfig` via `multi_drug_sizes` rather than hardcoded solely to `chain_4`.

### Target Architecture (Option B + `N > 2` Sub-Stages in Every Stage)

```mermaid
flowchart LR
    subgraph STAGE12["Stage 1 & Stage 2 Dependencies"]
        FETCHER["DDIFetcher<br/>(ddi_loader + substance_loader;<br/>133,455 pairs / 1,606 participants)"]
        REF["KnowledgeBuffer REF<br/>(brand / product / synonym ONLY;<br/>precise_ref_concept UNUSED in Phase 1)"]
    end

    subgraph STAGES["src/evaluation_ddi_rag/stages/ (Option B + Multi-Drug > 2)"]
        direction TB
        TOPO["_topology.py<br/>(Shared pair, one_interaction_multi N>2,<br/>and chained_multi N>=3/4/5 primitives)"]
        SA["surface_assigner.py<br/>(SurfaceAssigner — REF only)"]

        S1["one_interaction.py (stage_1: Pure DDIFetcher)<br/>• 1A: pair (N=2, Canonical)<br/>• 1B: one_interaction_multi (N>2, 1 DDI + hard distractors)"]
        S2["chained_interaction.py (stage_2: Pure DDIFetcher)<br/>• open_chain & triangle (N=3, Canonical)<br/>• No chained_multi sub-stage"]
        S3["mixed_complexity.py (stage_3: DDIFetcher + REF)<br/>• 3A: pair (N=2, Mixed)<br/>• 3B: multi-drug (N>2 distractors + open/triangle + chained_multi, Mixed)"]
        S4["high_level.py (stage_4: DDIFetcher + REF)<br/>• 4A: pair (N=2, High-Level)<br/>• 4B: multi-drug (N>2 distractors + open/triangle + chained_multi, High-Level)<br/>• Exclusively owns require_counterfactual_surface"]
    end

    subgraph DOWNSTREAM["Downstream Pipeline (Separate Issues)"]
        COLL["Sampling Collector"]
        NL["Natural Query Generation"]
        ANS["Answer Generation"]
    end

    TOPO --> FETCHER
    SA --> REF

    S1 --> TOPO
    S2 --> TOPO
    S3 --> TOPO
    S3 --> SA
    S4 --> TOPO
    S4 --> SA

    S1 & S2 & S3 & S4 --> COLL
    COLL --> NL
    COLL --> ANS
```

---

## 2. Empirical Feasibility Validation (`N = 2` and `N = 3, 4, 5` Multi-Drug Sub-Stages)

Live benchmarks on `KnowledgeBuffer` (`133,455` pairs, `1,606` participants) confirm both **100% yield** and **millisecond latency** for all `N > 2` sub-stages:

| Topology Primitive | Target Pool | Drug Count `N` | Yield (`50` target) | Checks / Attempts | Runtime |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `one_interaction_multi` (1 DDI + `N-2` hard DDInter distractors) | Full `ddi_loader` (`1,606`) | `N = 3` / `4` / `5` | `50 / 50` (`100%`) | `79` / `150` / `247` | `0.8` / `1.3` / `2.1 ms` |
| `one_interaction_multi` (1 DDI + `N-2` hard DDInter distractors) | High-Level (`1,515`) | `N = 3` / `4` / `5` | `50 / 50` (`100%`) | `79` / `151` / `237` | `0.6` / `1.0` / `1.5 ms` |
| `chained_multi` (connected, $\ge N-1$ DDIs, full partition) | Full `ddi_loader` (`1,606`) | `N = 4` / `5` | `50 / 50` (`100%`) | `50` / `50` | `8.9` / `11.6 ms` |
| `chained_multi` (connected, $\ge N-1$ DDIs, full partition) | High-Level (`1,515`) | `N = 4` / `5` | `50 / 50` (`100%`) | `52` / `50` | `6.6` / `11.2 ms` |

### Why Hard In-Corpus Distractors (`ddi_participants`) Are Essential for `one_interaction_multi` (`N > 2`)
- Distractor drugs $D_1, \dots, D_{N-2}$ are selected from `ddi_fetcher.ddi_participants` (substances that *do* have DDInter documents with other drugs) while strictly verifying `ddi_fetcher.is_non_interacting_pair(X, D_i)` against every drug $X$ in the group.
- This guarantees **exact ground truth** (`len(interacting_pairs) == 1`, `len(non_interacting_pairs) == N*(N-1)//2 - 1`, zero Exclusion Zone leakage, distinct `root_in` across all $N$ drugs) while genuinely challenging dense + BM25 retrievers on **Precision@K** and **MRR** under clinical polypharmacy noise.

---

## 3. Before vs. After Dependency & Sub-Stage Matrix

| Stage / Sampler | Constructor & Dependencies | Sub-Stage A (`N = 2`) | Sub-Stage B (`N > 2`, via `multi_drug_sizes`) | Eligible Pool (`/ 133,455` pairs) |
| :--- | :--- | :--- | :--- | :--- |
| **`stage_1`: `OneInteractionSampler`** | `(ddi_fetcher, config=None)`<br/>**Zero `SurfaceAssigner` / `REF`** | `pair` ($N = 2$, Canonical) | `one_interaction_multi` ($N > 2$, 1 DDI + $N-2$ hard distractors, Canonical) | **`133,455` (`100.0%`)** across all `1,606` participants |
| **`stage_2`: `ChainedInteractionSampler`** | `(ddi_fetcher, config=None)`<br/>**Zero `SurfaceAssigner` / `REF`** | *(N/A — chains require $N = 3$)* | `open_chain`, `triangle` ($N = 3$, Canonical; **no `chained_multi`**) | **`133,455` (`100.0%`)** across all `1,606` participants |
| **`stage_3`: `MixedComplexitySampler`** | `(ddi_fetcher, surface_assigner, config=None)` | `pair` ($N = 2$, 1 Canonical + 1 REF) | `one_interaction_multi` ($N > 2$) + `open_chain` / `triangle` ($N = 3$) + `chained_multi` ($N \ge 4$) — 1 Canonical + $N-1$ REF | **`133,380` (`99.94%`)** for $N = 2$; $\ge N-1$ REF-capable for $N > 2$ |
| **`stage_4`: `HighLevelSampler`** | `(ddi_fetcher, surface_assigner, config=None)`<br/>**Owns `require_counterfactual_surface`** | `pair` ($N = 2$, 100% High-Level) | `one_interaction_multi` ($N > 2$) + `open_chain` / `triangle` ($N = 3$) + `chained_multi` ($N \ge 4$) — 100% High-Level | **`123,990` (`92.91%`)** when `require_counterfactual_surface=True` (`127,892` / `95.83%` when `False`) |

---

## 4. Detailed Module-by-Module Refactor Specifications

### 4.1 Target File Layout (`src/evaluation_ddi_rag/stages/`)

```text
src/evaluation_ddi_rag/stages/
├── __init__.py                 # Public exports (unchanged public class names)
├── models.py                   # SamplingConfig (multi_drug_sizes + per-stage quotas), SampledGroup, SamplingType, PairTopology
├── _topology.py                # [NEW] Shared pure topology engine (pair, one_interaction_multi, chained_multi; zero REF)
├── surface_assigner.py         # Stateless REF surface selector (used ONLY by stage_3 and stage_4)
├── one_interaction.py          # stage_1: Pure DDIFetcher Canonical sampler (1A pair + 1B one_interaction_multi)
├── chained_interaction.py      # stage_2: Pure DDIFetcher Canonical sampler (N=3 open_chain/triangle only; no chained_multi)
├── mixed_complexity.py         # stage_3: Independent DDIFetcher + SurfaceAssigner mixed sampler (3A pair + 3B multi-drug)
└── high_level.py               # stage_4: Independent DDIFetcher + SurfaceAssigner high-level sampler (4A pair + 4B multi-drug)
```

---

### 4.2 `stages/models.py` — Updated `PairTopology` & `SamplingConfig`

1. **Generalize `PairTopology` for arbitrary `N > 2` multi-drug queries:**

```python
PairTopology = Literal[
    "pair",  # N = 2, 1 interacting pair, 0 non-interacting
    "one_interaction_multi",  # N > 2, 1 interacting pair + (N*(N-1)//2 - 1) non-interacting distractors
    "open_chain",  # N = 3, 2 interacting pairs + 1 verified non-interacting pair
    "triangle",  # N = 3, 3 interacting pairs + 0 non-interacting pairs
    "chained_multi",  # N >= 4, connected subgraph with >= N-1 interacting pairs & complete partition
]
```

2. **Expand `SamplingConfig` with `multi_drug_sizes` and per-stage `N = 2` / `N > 2` quotas + `__post_init__` validation:**

```python
@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Deterministic configuration for independent Stage 3 sampling stages (stages 1-4)."""

    seed: int = 42

    # Multi-drug (> 2) drug-count cardinalities shared across all stages (must all be > 2)
    multi_drug_sizes: tuple[int, ...] = (3, 4)

    # Stage 1: One Interaction (Canonical, pure ddi_loader)
    n_one_interaction: int = 100
    n_one_interaction_multi: int = 50

    # Stage 2: Chained Interaction (Canonical, pure ddi_loader, N = 3 only — no chained_multi)
    n_chained_open: int = 50
    n_chained_triangle: int = 50

    # Stage 3: Mixed Complexity (independent N = 2 and N > 2 sampling over DDIFetcher + REF)
    n_mixed_pairs: int = 50
    n_mixed_one_interaction_multi: int = 25
    n_mixed_open: int = 25
    n_mixed_triangle: int = 25
    n_mixed_chained_multi: int = 15

    # Stage 4: High-Level Full Brand/Alias (independent N = 2 and N > 2 sampling over DDIFetcher + REF)
    n_high_level_pairs: int = 50
    n_high_level_one_interaction_multi: int = 25
    n_high_level_open: int = 25
    n_high_level_triangle: int = 25
    n_high_level_chained_multi: int = 15

    # Shared stratification & cap controls
    severity_ratios: tuple[tuple[SeverityLevel, float], ...] = (
        ("Major", 0.35),
        ("Moderate", 0.35),
        ("Minor", 0.15),
        ("Unknown", 0.15),
    )
    min_pin_pair_ratio: float = 0.15
    max_entity_appearances: int = 10
    max_attempts: int = 100_000

    # Stage 4 lexical-collapse control (strictly scoped to HighLevelSampler)
    require_counterfactual_surface: bool = True

    def __post_init__(self) -> None:
        if not self.multi_drug_sizes or any(k <= 2 for k in self.multi_drug_sizes):
            raise ValueError(
                f"multi_drug_sizes must contain integers strictly > 2, got {self.multi_drug_sizes}."
            )
        has_chained_multi = (
            self.n_mixed_chained_multi > 0 or self.n_high_level_chained_multi > 0
        )
        if has_chained_multi and not any(k >= 4 for k in self.multi_drug_sizes):
            raise ValueError(
                "chained_multi sub-stages require at least one size >= 4 in multi_drug_sizes."
            )
```

3. **Group ID Prefixes (Unambiguous per Stage):**
   - `stage_1`: `pair_0001`, ... (`pair` and `one_interaction_multi`)
   - `stage_2`: `chain_0001`, ... (`open_chain`, `triangle`)
   - `stage_3`: `mixed_0001`, ... (`pair`, `one_interaction_multi`, `open_chain`, `triangle`, `chained_multi`)
   - `stage_4`: `high_0001`, ... (`pair`, `one_interaction_multi`, `open_chain`, `triangle`, `chained_multi`)

---

### 4.3 `stages/_topology.py` — Shared Pure Topology Engine (Zero Duplication, Zero `REF`)

Extract three parameterized primitives backed strictly by `DDIFetcher`:

1. **`RawTopologyGroup` (`@dataclass(frozen=True, slots=True)`)** + **`build_canonical_entity(ddi_fetcher, rxcui)`** + **`derive_stage_rng(seed, stage_name)`**:
   - `build_canonical_entity` reads `ddi_fetcher.buffer.rxcui_to_substance_concept` (part of `substance_loader`, zero `REF`).
   - `derive_stage_rng(seed, stage_name)` returns `random.Random(f"{seed}:{stage_name}")` so independent stages are deterministic without colliding shuffle orders.

2. **`sample_stratified_pairs(...) -> list[RawTopologyGroup]`** (`topology = "pair"`):
   - Stratified across `severity_ratios` (`dict[SeverityLevel, int]` preserving strict Pyright literal typing) and `min_pin_pair_ratio`, honoring `max_entity_appearances`, optional `pair_filter(a, b)`, and optional `exclude_group_keys`.

3. **`sample_one_interaction_multi(...) -> list[RawTopologyGroup]`** (`topology = "one_interaction_multi"`):
   - Signature:
     ```python
     def sample_one_interaction_multi(
         ddi_fetcher: DDIFetcher,
         n_groups: int,
         *,
         drug_sizes: tuple[int, ...],
         severity_ratios: tuple[tuple[SeverityLevel, float], ...],
         min_pin_pair_ratio: float,
         max_entity_appearances: int,
         max_attempts: int,
         rng: random.Random,
         pair_filter: Callable[[str, str], bool] | None = None,
         distractor_filter: Callable[[str], bool] | None = None,
         group_filter: Callable[[tuple[str, ...]], bool] | None = None,
         exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
     ) -> list[RawTopologyGroup]:
     ```
   - Draws stratified base interacting pairs `(a, b)` and expands each pair to target size `N` (cycled evenly across `drug_sizes`, e.g., `3, 4, 3, 4, ...`) by attaching `N - 2` hard distractors from `ddi_fetcher.ddi_participants`:
     - Enforces distinct `root_in` across all `N` drugs.
     - Enforces `ddi_fetcher.is_non_interacting_pair(x, d)` for every `x` already in the group.
     - Guarantees `len(interacting_pairs) == 1` and `len(non_interacting_pairs) == N * (N - 1) // 2 - 1`.
     - Enforces `group_filter` (e.g., Stage 3 ensuring $\ge N - 1$ drugs have `REF` forms) and `exclude_group_keys`.

4. **`sample_chained_topologies(...) -> list[RawTopologyGroup]`** (`open_chain`, `triangle`, and general `chained_multi` for any `N >= 4`):
   - Signature:
     ```python
     def sample_chained_topologies(
         ddi_fetcher: DDIFetcher,
         *,
         n_open: int,
         n_triangle: int,
         max_entity_appearances: int,
         max_attempts: int,
         rng: random.Random,
         n_chained_multi: int = 0,
         chained_multi_sizes: tuple[int, ...] = (),
         substance_filter: Callable[[str], bool] | None = None,
         group_filter: Callable[[tuple[str, ...]], bool] | None = None,
         exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
     ) -> list[RawTopologyGroup]:
     ```
   - Replaces the old hardcoded 4-nested-loop `chain_4` implementation with randomized connected spanning-tree expansion for any target size `N` cycled across `chained_multi_sizes` (e.g., `(4,)` or `(4, 5)`).
   - Verifies complete $\binom{N}{2}$ partition invariant (`len(interacting) + len(non_interacting) == N * (N - 1) // 2`), zero Exclusion Zone ambiguity, distinct `root_in` across all `N` drugs, and `len(interacting) >= N - 1`.

---

### 4.4 Stage-by-Stage Sampler Contracts

#### `stage_1`: `OneInteractionSampler` (`stages/one_interaction.py`)
- `__init__(self, ddi_fetcher: DDIFetcher, config: SamplingConfig | None = None) -> None` (**zero `SurfaceAssigner` / `REF`**).
- `sample(self, *, exclude_group_keys: AbstractSet[frozenset[str]] | None = None) -> list[SampledGroup]`:
  - **Sub-Stage 1A (`N = 2`):** `sample_stratified_pairs` (`n_one_interaction`, `pair_filter=None`).
  - **Sub-Stage 1B (`N > 2`):** `sample_one_interaction_multi` (`n_one_interaction_multi`, `drug_sizes=config.multi_drug_sizes`, `pair_filter=None`, `distractor_filter=None`).
  - All entities built via `build_canonical_entity` (`100%` `"Canonical"`).

#### `stage_2`: `ChainedInteractionSampler` (`stages/chained_interaction.py`)
- `__init__(self, ddi_fetcher: DDIFetcher, config: SamplingConfig | None = None) -> None` (**zero `SurfaceAssigner` / `REF`**).
- `sample(self, *, exclude_group_keys: AbstractSet[frozenset[str]] | None = None) -> list[SampledGroup]`:
  - Samples **$N = 3$ canonical topologies only**: `open_chain` (`n_chained_open`) and `triangle` (`n_chained_triangle`) via `sample_chained_topologies(..., n_chained_multi=0)`.
  - **No `chained_multi` sub-stage** in `stage_2` (`chained_multi` is reserved for `stage_3` and `stage_4`, while `stage_1`, `stage_3`, and `stage_4` carry `N > 2` multi-drug expansion sub-stages).
  - All entities built via `build_canonical_entity` (`100%` `"Canonical"`).

#### `stage_3`: `MixedComplexitySampler` (`stages/mixed_complexity.py`)
- `__init__(self, ddi_fetcher: DDIFetcher, surface_assigner: SurfaceAssigner, config: SamplingConfig | None = None) -> None`.
- `sample(self, *, exclude_group_keys: AbstractSet[frozenset[str]] | None = None) -> list[SampledGroup]`:
  - **Sub-Stage 3A (`N = 2`):** `sample_stratified_pairs` (`n_mixed_pairs`) with `pair_filter = lambda a, b: sa.can_support_mixed_non_canonical(a) or sa.can_support_mixed_non_canonical(b)`.
  - **Sub-Stage 3B (`N > 2`):**
    - `sample_one_interaction_multi` (`n_mixed_one_interaction_multi`, `drug_sizes=config.multi_drug_sizes`) +
    - `sample_chained_topologies` (`n_mixed_open`, `n_mixed_triangle`, `n_mixed_chained_multi`)
    - Both enforce `group_filter = lambda cuis: sum(sa.can_support_mixed_non_canonical(c) for c in cuis) >= len(cuis) - 1`.
  - **Generalized Smart Canonical Slot Pinning (works for any $N \ge 2$):**
    - If `1` drug in the group lacks non-canonical `REF` forms, pin `"Canonical"` to that drug; otherwise pick `canonical_idx` uniformly via `rng`.
    - Assign the remaining $N - 1$ drugs deterministically cycling through `("Brand", "Product", "Synonym")` preference orders via `surface_assigner.assign_mixed_non_canonical()`.
    - **Zero `"PreciseIngredient"`** across all $N$.

#### `stage_4`: `HighLevelSampler` (`stages/high_level.py`)
- `__init__(self, ddi_fetcher: DDIFetcher, surface_assigner: SurfaceAssigner, config: SamplingConfig | None = None) -> None`.
- `sample(self, *, exclude_group_keys: AbstractSet[frozenset[str]] | None = None) -> list[SampledGroup]`:
  - Eligibility & assignment strictly controlled by `self.config.require_counterfactual_surface`:
    - `True` (default): `is_eligible = sa.can_support_high_level`, assign via `sa.assign_high_level(cui, rng=rng)` (enforces `canonical_name.lower() not in surface_form.lower()`).
    - `False`: `is_eligible = sa.can_support_mixed_non_canonical`, assign via `sa.assign_mixed_non_canonical(cui, rng=rng, preferred_order=("Brand", "Synonym", "Product"))`.
  - **Sub-Stage 4A (`N = 2`):** `sample_stratified_pairs` (`n_high_level_pairs`, `pair_filter = lambda a, b: is_eligible(a) and is_eligible(b)`).
  - **Sub-Stage 4B (`N > 2`):**
    - `sample_one_interaction_multi` (`n_high_level_one_interaction_multi`, `drug_sizes=config.multi_drug_sizes`, `pair_filter` + `distractor_filter=is_eligible`) +
    - `sample_chained_topologies` (`n_high_level_open`, `n_high_level_triangle`, `n_high_level_chained_multi`, `substance_filter=is_eligible`).
  - **Zero `"Canonical"` and zero `"PreciseIngredient"`** across all $N$.

---

## 5. Verification & Test Migration Plan (`tests/test_stage3_stages.py`)

1. **`SamplingConfig` Validation Tests:**
   - Reject `multi_drug_sizes` containing `<= 2` or empty tuple.
   - Reject `n_*_chained_multi > 0` when `multi_drug_sizes` has no size `>= 4`.
2. **Pure `DDIFetcher` Decoupling Guard (Stages 1 & 2):**
   - `OneInteractionSampler(ddi_fetcher, config)` and `ChainedInteractionSampler(ddi_fetcher, config)` take zero `SurfaceAssigner` argument.
   - Static check verifying `one_interaction.py`, `chained_interaction.py`, and `_topology.py` contain zero imports of `SurfaceAssigner` or `*_ref_concept`.
3. **Stage 1 (`OneInteractionSampler`) Sub-Stages 1A (`N = 2`) & 1B (`N > 2`) Tests:**
   - Verify exact counts for `pair` and `one_interaction_multi` across configured `multi_drug_sizes` (e.g., `(3, 4)` and `(3, 4, 5)`).
   - For every `one_interaction_multi` group of size $N$: verify `len(interacting_pairs) == 1`, `len(non_interacting_pairs) == N*(N-1)//2 - 1`, every non-interacting pair passes `ddi_fetcher.is_non_interacting_pair()`, every distractor is an active `ddi_participant`, distinct `root_in`, and 100% `"Canonical"`.
4. **Stage 2 (`ChainedInteractionSampler`) Tests ($N = 3$ Only, No `chained_multi`):**
   - Verify `open_chain` and `triangle` satisfy complete $\binom{3}{2} = 3$ partition invariants, distinct `root_in`, zero Exclusion Zone leakage, 100% `"Canonical"`, and zero `chained_multi` groups emitted.
5. **Stage 3 (`MixedComplexitySampler`) Sub-Stages 3A (`N = 2`) & 3B (`N > 2`) Tests:**
   - Verify exact counts across all 5 sub-quotas (`pair`, `one_interaction_multi`, `open_chain`, `triangle`, `chained_multi`).
   - Verify `1 Canonical` + `N - 1` non-canonical Phase-1 forms (`Brand`/`Product`/`Synonym`), zero `PreciseIngredient`, single-ingredient guards, and smart canonical pinning for canonical-only substances.
6. **Stage 4 (`HighLevelSampler`) Sub-Stages 4A (`N = 2`) & 4B (`N > 2`) Tests:**
   - Verify exact counts across all 5 sub-quotas, zero `Canonical`, zero `PreciseIngredient`, single-ingredient guards.
   - Verify both `require_counterfactual_surface=True` (100% lexical non-overlap) and `require_counterfactual_surface=False`.
7. **Cross-Stage Disjointness & Determinism Tests:**
   - Identical outputs across repeated runs with identical seed.
   - Passing `exclude_group_keys` across stages yields zero overlapping drug sets.
8. **Quality Gates:**
   - `uv run pyright` → `0 errors, 0 warnings, 0 informations`
   - `uv run ruff check .` → `All checks passed!`
   - `uv run ruff format --check .` → `All files formatted`
   - `uv run pytest -v` → `100% pass`

---

## 6. Actionable Implementation Checklist

- [ ] **Step 1:** Update `src/evaluation_ddi_rag/stages/models.py` (`PairTopology` with `one_interaction_multi` & `chained_multi`; `SamplingConfig` with `multi_drug_sizes`, per-stage `N=2`/`N>2` quotas, and `__post_init__` validation).
- [ ] **Step 2:** Create `src/evaluation_ddi_rag/stages/_topology.py` with `RawTopologyGroup`, `build_canonical_entity`, `derive_stage_rng`, `sample_stratified_pairs`, `sample_one_interaction_multi`, and generalized `sample_chained_topologies` ($N = 3$ and arbitrary $N \ge 4$).
- [ ] **Step 3:** Refactor `src/evaluation_ddi_rag/stages/one_interaction.py` (pure `DDIFetcher`, Sub-Stage 1A `pair` + Sub-Stage 1B `one_interaction_multi`, zero `REF`).
- [ ] **Step 4:** Refactor `src/evaluation_ddi_rag/stages/chained_interaction.py` (pure `DDIFetcher`, $N = 3$ `open_chain`/`triangle` only — no `chained_multi`, zero `REF`).
- [ ] **Step 5:** Refactor `src/evaluation_ddi_rag/stages/mixed_complexity.py` (independent `DDIFetcher` + `SurfaceAssigner`, Sub-Stage 3A `pair` + Sub-Stage 3B `N > 2` multi-drug, generalized smart canonical-slot pinning).
- [ ] **Step 6:** Refactor `src/evaluation_ddi_rag/stages/high_level.py` (independent `DDIFetcher` + `SurfaceAssigner`, Sub-Stage 4A `pair` + Sub-Stage 4B `N > 2` multi-drug, exclusively owning `require_counterfactual_surface`).
- [ ] **Step 7:** Update `tests/test_stage3_stages.py` covering config validation, decoupling guards, `N = 2` & `N > 2` sub-stages across all 4 stages, smart canonical pinning, `exclude_group_keys`, and determinism.
- [ ] **Step 8:** Run full validation suite (`uv run pyright`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -v`) and verify 100% pass rate.
