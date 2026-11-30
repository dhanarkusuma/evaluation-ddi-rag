# Implementation Plan: Knowledge-Base Surface Parity & PIN Scorer Alignment (Execution Roadmap for Issue #25)

| Field | Value |
| :--- | :--- |
| **Parent Specification** | Issue [#25](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/25) (`plan_diff.md`) |
| **Target Repository** | `dhanarkusuma/evaluation-ddi-rag` (`v0.2.0` -> `v0.2.1`) |
| **Scope** | **Diff A** (RXNORM-only Synonym Filtering & Alias Cap), **Diff B** (Exact K2 Top-10 Brand/Product Cap Parity), **Diff C** (Surface-Narrowed `IN -> PIN` Matching in `QAEnricher` & `DrugNormalizer`), + Dataset `4166759` Test Sync |
| **Embedding Cost** | **$0** — Existing `../ddi-rag/output/K2` corpus (`2026-11-29`, `only_rxnorm=true`, `alias_cap=10`, `160,235` docs) is verified 100% compatible (`0` missing `doc_id`s, `0` missing interacting surfaces). **No K2 rebuild required.** |
| **Out of Scope** | **Diff D** (`kg-ddi-qa` `ContextBuilder` ATC category formatting — tracked separately in `kg_adjustment.md` for `../kg-ddi-qa`) |

---

## 1. Execution Dependency Graph

```mermaid
flowchart TD
    P0["Phase 0: Zero-Cost Env Pointer Check<br/>.env -> ../ddi-rag/output/K2/documents.jsonl"] --> P1["Phase 1: DatasetConfig Parity Fields<br/>config.py, .env.example, .env"]
    P1 --> P2["Phase 2: Diff A — Synonym Filtering & Cap<br/>loaders/resolver.py, loaders/buffer.py"]
    P1 --> P3["Phase 3: Diff B — Exact K2 Product/Brand Cap<br/>loaders/concepts.py, loaders/buffer.py, stages/surface_assigner.py"]
    P1 --> P4["Phase 4: Diff C — Surface-Narrowed PIN Scorer<br/>qa_builder/models.py, qa_builder/enricher.py, evaluators/normalizer.py"]
    P2 & P3 & P4 --> P5["Phase 5: Test Sync (4166759) & Parity Test Suite<br/>test_cli.py, test_stage1_loaders.py, test_stage2_fetchers.py, test_knowledge_parity.py"]
    P5 --> P6["Phase 6: Quality Gates & Benchmark Regeneration<br/>pytest + ruff + pyright + build-qa-benchmark + smoke check"]
```

---

## 2. Phase-by-Phase Engineering Tasks & Exact Code Contracts

### Phase 0: Zero-Cost Environment Alignment (No K2 Rebuild)
- [ ] **T0.1** — Verify `.env` sets `HYBRID_RAG_K2_DOCS_PATH=../ddi-rag/output/K2/documents.jsonl` (the fresh `2026-11-29` `only_rxnorm=true` build) rather than the stale Nov 11 local copy under `evaluation-ddi-rag/output/K2/documents.jsonl`.
- [ ] **T0.2** — Verify `datasets` submodule HEAD is `416675980862c35fcfe4413b1732e6d7f3454928` (`14,718` IN + `3,688` PIN = `18,406` substances).
- [ ] **T0.3** — Confirm `../kg-ddi-qa` Neo4j instance matches `reports/validation_report.md` (`14,718` RxNorm `:Ingredient`, `325` DDInter `:Ingredient`, `3,688` `:PreciseIngredient`, `1,958` `:Synonym`, `5,104` `:Brand`, `9,686` `:Product`, `160,235` `:DDI`).

---

### Phase 1: Configuration Layer (`DatasetConfig`)
**Target Files:**
- `src/evaluation_ddi_rag/config.py`
- `.env.example`
- `.env`

**Implementation Tasks:**
- [ ] **T1.1** — Add helper parsers in `src/evaluation_ddi_rag/config.py`:
  - `_parse_env_bool(raw: str, default: bool) -> bool` (accepts `"true"`, `"1"`, `"yes"` case-insensitively; `"false"`, `"0"`, `"no"` -> `False`).
  - `_parse_optional_cap(raw: str, default: int | None) -> int | None` (parses positive integers; `"0"`, negative, or `"none"`/`""` -> `None` meaning uncapped).
- [ ] **T1.2** — Extend `DatasetConfig` with backward-compatible defaults aligned verbatim with `kg-ddi-qa` and `ddi-rag` env var names:
  ```python
  only_rxnorm: bool = True
  alias_cap: int | None = 10
  product_cap: int | None = 10
  ```
- [ ] **T1.3** — Update `DatasetConfig.__post_init__()` to validate `alias_cap is None or alias_cap > 0` and `product_cap is None or product_cap > 0`.
- [ ] **T1.4** — Wire `BUILD_KNOWLEDGE_ONLY_RXNORM` (default `"true"`), `ALIAS_CAP` (default `"10"`), and `PRODUCT_CAP` (default `"10"`) inside `DatasetConfig.from_env()`.
- [ ] **T1.5** — Document all 3 variables in `.env.example` and add them to `.env`.

**Acceptance Criteria:**
- `DatasetConfig(...)` instantiated with only the 6 path args remains 100% backward compatible (defaults to `only_rxnorm=True`, `alias_cap=10`, `product_cap=10`).
- Setting `BUILD_KNOWLEDGE_ONLY_RXNORM=false`, `ALIAS_CAP=0`, `PRODUCT_CAP=0` cleanly disables filtering/capping for ablation runs.

---

### Phase 2: Diff A — Synonym Provenance Filtering & Alias Cap Parity
**Target Files:**
- `src/evaluation_ddi_rag/loaders/resolver.py`
- `src/evaluation_ddi_rag/loaders/buffer.py`

**Implementation Tasks:**
- [ ] **T2.1** — Add `normalize_name(name: str | None) -> str` in `loaders/resolver.py` matching `kg-ddi-qa/src/ddi_qa/knowledge_graph/normalization.py` and `ddi-rag/src/ddi_rag/document_build/resolver.py` verbatim:
  - Strip whitespace; return `""` if `None`, empty, or `"nan"`.
  - Lowercase, collapse internal whitespace (`re.sub(r"\s+", " ", text)`), and `.strip(". \t\r\n")`.
- [ ] **T2.2** — Add `_is_rxnorm_source(source: str) -> bool` returning `source.strip().lower() in {"rxnorm", "rxnav_rxnorm"}`.
- [ ] **T2.3** — Update `load_synonyms()` and `load_resolver_buffer()` with keyword-only args `only_rxnorm: bool = True` and `alias_cap: int | None = 10`:
  - **Invariant 1 (`synonym_ref_loader`):** MUST remain **unfiltered and uncapped** (IN first, PIN second) so `load_ddi_dataset()` continues resolving exactly **`133,455` unique DDI pairs** (`184,246` rows) with zero drift from `kg-ddi-qa` and `ddi-rag`.
  - **Invariant 2 (`synonym_ref_concept`):**
    1. Skip rows whose `rx_cui` is not in `rxcui_to_substance_concept`.
    2. Normalize canonical name with `normalize_name(substance.name)` and skip any alias where `normalize_name(alias_name)` is empty or equals `canonical_norm`.
    3. When `only_rxnorm=True`, parse `alias_obj.get("source", [])` (supporting `list` and `str` defensively) and skip unless `any(_is_rxnorm_source(s) for s in sources)`.
    4. Deduplicate per `rx_cui` using `normalize_name(alias_name)`.
    5. Sort each concept's alias list deterministically by `(normalize_name(s), s.lower())` and slice `[:alias_cap]` when `alias_cap is not None`.
- [ ] **T2.4** — Pass `only_rxnorm=config.only_rxnorm` and `alias_cap=config.alias_cap` inside `KnowledgeBuffer.from_config()`.

**Acceptance Criteria:**
- With defaults (`only_rxnorm=True, alias_cap=10`): `sum(len(v) for v in buffer.synonym_ref_concept.values()) == 1_958` (`1,836` IN + `122` PIN) — exact `0`-diff parity with Neo4j `:Synonym` and `ddi-rag` `K2`.
- `len(buffer.ddi_loader) == 133_455` unchanged.
- Zero `DRUGBANK`-only aliases present in `buffer.synonym_ref_concept`.

---

### Phase 3: Diff B — Exact K2 Top-10 Brand/Product Cap Parity
**Target Files:**
- `src/evaluation_ddi_rag/loaders/concepts.py`
- `src/evaluation_ddi_rag/loaders/buffer.py`
- `src/evaluation_ddi_rag/stages/surface_assigner.py`

**Architectural Boundary:**
- `KnowledgeBuffer.brand_ref_concept` and `KnowledgeBuffer.product_ref_concept` **MUST remain 100% uncapped** so `DrugNormalizer`, `SurfaceLinkingIndex`, `DocumentLinker`, and `KGDDIAdapter` never lose resolution coverage on out-of-cap brands/products.
- Add dedicated immutable capped maps on `KnowledgeBuffer`:
  - `capped_brand_ref_concept: dict[str, tuple[str, ...]]`
  - `capped_product_ref_concept: dict[str, tuple[str, ...]]`

**Implementation Tasks:**
- [ ] **T3.1** — In `loaders/concepts.py`, during the single pass over `rx_norm_brand_products.csv`, track `ddi-rag`-identical raw brand/product indexes per RxCUI:
  - Skip rows with missing/`"nan"` `brand_rxcui` or `product_rxcui`, malformed Python literals, or empty `ingredients` + `precise_ingredients`.
  - Deduplicate rows by `product_rxcui` (`seen_product_rxcuis`), recording `(brand_name, product_name)` under every linked `IN` and `PIN` RxCUI.
- [ ] **T3.2** — Add helper `build_k2_capped_surface_maps(...)` in `loaders/concepts.py` taking `brand_ref_concept`, `product_ref_concept`, `raw_brands_by_cui`, `raw_products_by_cui`, `rxcui_to_substance_concept`, `in_to_pin_rxcuis`, and `product_cap: int | None`:
  - If `product_cap is None`: return uncapped copies of `brand_ref_concept` and `product_ref_concept`.
  - Otherwise, for each concept `cui`:
    1. Start with `raw_brands_by_cui.get(cui, [])` and `raw_products_by_cui.get(cui, [])`.
    2. If `cui` has `tty == "IN"`, extend with `raw_*_by_cui.get(pin_cui, [])` for every `pin_cui in in_to_pin_rxcuis.get(cui, ())` (mirroring `ddi-rag` `ParticipantResolver.get_products_and_brands()` lines 423–427).
    3. Deduplicate by `normalize_name`, sort by `s.lower()`, and take `[:product_cap]` to compute `k2_brand_window` and `k2_product_window` (normalized lowercase sets).
    4. Intersect `brand_ref_concept.get(cui, ())` with `k2_brand_window` and `product_ref_concept.get(cui, ())` with `k2_product_window`.
- [ ] **T3.3** — Wire `capped_brand_ref_concept` and `capped_product_ref_concept` into `ReferenceConceptsResult` and `KnowledgeBuffer.from_config()` using `config.product_cap`.
- [ ] **T3.4** — Update `SurfaceAssigner.get_single_brands(rxcui)` and `SurfaceAssigner.get_single_products(rxcui)` in `src/evaluation_ddi_rag/stages/surface_assigner.py` to read from `self.buffer.capped_brand_ref_concept` and `self.buffer.capped_product_ref_concept` while preserving exact method signatures and single-ingredient filtering.
- [ ] **T3.5** — Verify static decoupling invariants in `tests/test_stage3_stages.py::test_decoupled_static_boundaries` and `test_zero_precise_ref_concept_in_stages` remain 100% intact.

**Acceptance Criteria:**
- Exact `0 / 18,406` concept window mismatches against `ddi-rag`'s `ParticipantResolver.get_products_and_brands(concept, cap=10)`.
- Multi-ingredient crowding edge cases (e.g., `pseudoephedrine` `8896`, `folic acid` `4511`) no longer emit out-of-window single-ingredient brands (`Sudafed`, `Folacin`) when `product_cap=10`.
- `KnowledgeBuffer.brand_ref_concept` (`5,104` homogeneous brands) and `product_ref_concept` (`16,652` mappings) remain 100% uncapped.

---

### Phase 4: Diff C — Surface-Narrowed `IN -> PIN` Pair Matching in `QAEnricher` & `DrugNormalizer`
**Target Files:**
- `src/evaluation_ddi_rag/qa_builder/models.py`
- `src/evaluation_ddi_rag/qa_builder/enricher.py`
- `src/evaluation_ddi_rag/evaluators/normalizer.py`

**Implementation Tasks:**
- [ ] **T4.1** — Extend `GroundTruthInteraction` (`qa_builder/models.py`) with optional backward-compatible field:
  ```python
  effective_rxcuis: tuple[str, str] | None = None
  ```
  - In `to_dict()`: include `"effective_rxcuis": list(self.effective_rxcuis)` when `self.effective_rxcuis is not None`.
  - In `from_dict()`: parse `data.get("effective_rxcuis")` into canonically sorted `(min, max)` tuple if present, else `None`.
- [ ] **T4.2** — Update `QAEnricher.enrich_group()` (`qa_builder/enricher.py`):
  - Compute `effective_sorted = (eff_a, eff_b) if eff_a < eff_b else (eff_b, eff_a)`.
  - Pass `effective_rxcuis=effective_sorted` when constructing `GroundTruthInteraction`.
- [ ] **T4.3** — Update `DrugNormalizer.matches_ground_truth()` (`evaluators/normalizer.py`) with strict resolution-type gating:
  1. **Exact Match (All Types):** Return `True` if `cand_set` equals `frozenset(gt.sampled_rxcuis)`, `frozenset(gt.effective_rxcuis)` (if set), or any `frozenset(res_key)` in `gt.resolved_ddi_rxcuis`.
  2. **Explicit PIN Guard (`IN-PIN-EXPLICIT`, `PIN-PIN-EXPLICIT`, `IN-IN`):** Return `False` (strictly enforces Rule 1 — **zero upward `PIN -> IN` projection**).
  3. **Full Inheritance Lattice (`IN-PIN-INHERITED`, `PIN-PIN-INHERITED`):**
     - If `gt.effective_rxcuis` is populated `(e_a, e_b)`: accept iff `cand_set` belongs to `{frozenset((x, y)) for x in (e_a, root_in(e_a)) for y in (e_b, root_in(e_b)) if x != y}`. This cleanly accepts `(PIN_a, PIN_b)`, `(PIN_a, IN_b)`, `(IN_a, PIN_b)`, and `(IN_a, IN_b)`.
     - If `gt.effective_rxcuis is None` (legacy JSONL fallback): check `resolve_ddi_pair_keys(self.fetcher, resolved_a, resolved_b)` — accept iff it resolves via an inherited `resolution_type` to a subset of `gt.resolved_ddi_rxcuis` (guarantees no unrelated sibling `PIN` with a conflicting explicit DDI override can ever match).
  4. **Partial Inheritance Guard (`PIN-PIN-INHERITED-PARTIAL`):**
     - For each resolved pair `(r_a, r_b)` in `gt.resolved_ddi_rxcuis`, one endpoint is an explicit `PIN` (say `r_pin`) and the other is an inherited `IN` (`r_in`).
     - If `gt.effective_rxcuis` is populated `(e_a, e_b)`: find the effective endpoint `e_inh` whose `root_in(e_inh) == r_in`, and allow `{r_pin} x {e_inh, r_in}` ONLY — **strictly forbidding** upward `(root_in(r_pin), r_in)` projection on the explicit `PIN` side!
     - If `gt.effective_rxcuis is None`: verify `resolve_ddi_pair_keys(self.fetcher, resolved_a, resolved_b)` returns a `resolved_ddi_rxcuis` intersecting `gt.resolved_ddi_rxcuis` (automatically rejects `(IN, IN)` because `(IN, IN)` does not resolve to the explicit `IN-PIN` pair).
- [ ] **T4.4** — Update `DrugNormalizer.align_pairs()` Pass 1 to prioritize exact `sampled_rxcuis` or `effective_rxcuis` matches before Pass 2 calls `matches_ground_truth()`.

**Acceptance Criteria:**
- All `15` previously rejected valid predictions in `outputs/qa_kg_ddi.jsonl` (`9` `IN-PIN-INHERITED` + `6` `PIN-PIN-INHERITED`) and `1` in `outputs/qa_hybrid_k2_5_3.jsonl` now match cleanly.
- All `3` genuine upward-projection errors (`q_0102`, `q_0103`, `q_0105` — parent `trastuzumab` substituted for explicit `trastuzumab deruxtecan` / `ado-trastuzumab emtansine`) remain strictly rejected.
- `EvidenceScorer`, `QAScorer`, and `ErrorTaxonomyClassifier` inherit the fix automatically with zero duplicated logic.

---

### Phase 5: Dataset `4166759` Test Synchronization & Parity Regression Suite
**Target Files:**
- `tests/test_cli.py`
- `tests/test_stage1_loaders.py`
- `tests/test_stage2_fetchers.py`
- `tests/test_knowledge_parity.py` *(new)*

**Implementation Tasks:**
- [ ] **T5.1** — Update stale `f569477` count assertions to `4166759`:
  - `tests/test_cli.py::test_cli_summary_json`: `pin_substances` `3659 -> 3688`, `total_substances` `18377 -> 18406`.
  - `tests/test_stage1_loaders.py::test_substance_loader_counts`: `3_659 -> 3_688`, `18_377 -> 18_406`.
  - `tests/test_stage1_loaders.py::test_knowledge_buffer_immutable_tuples_and_pure_rxnorm_ref`:
    - `len(knowledge_buffer.precise_ref_concept)` `2_480 -> 2_496`.
    - Replace `knowledge_buffer.synonym_ref_concept["11289"]` (warfarin has only `DRUGBANK` synonyms, so under `only_rxnorm=True` it is intentionally absent) with verified `RXNORM`-synonym RxCUI `"74"` (*4-aminobenzoic acid* -> `("aminobenzoic acid",)`), and assert `"11289" not in knowledge_buffer.synonym_ref_concept`.
  - `tests/test_stage2_fetchers.py::test_fetcher_substance_pools_and_separation`:
    - `len(non_participants)` `16_771 -> 16_800` (`18_406 - 1_606`).
    - `len(fetcher_n2.get_non_participant_substances())` `16_727 -> 16_756` (`16_800 - 44`).
- [ ] **T5.2** — Create `tests/test_knowledge_parity.py` with comprehensive unit & integration tests:
  1. `test_diff_a_rxnorm_only_synonyms_and_ddi_resolution_invariance`:
     - Exact `1,958` synonyms (`1,836` IN + `122` PIN) under default `only_rxnorm=True, alias_cap=10`.
     - `133,455` `ddi_loader` pairs preserved verbatim.
     - Uncapped/all-source toggle (`only_rxnorm=False, alias_cap=None`) restores full `20,700+` aliases.
  2. `test_diff_b_exact_k2_product_brand_cap_parity`:
     - Verify `SurfaceAssigner` respects `product_cap=10` over the exact K2 window (asserting crowded drugs like `8896` *pseudoephedrine* and `4511` *folic acid* return `()` for single-ingredient brands under `product_cap=10`, while returning `("Sudafed", ...)` and `("Folacin", "Quiofic")` when `product_cap=None`).
     - Verify `KnowledgeBuffer.brand_ref_concept` and `product_ref_concept` remain uncapped under `product_cap=10`.
  3. `test_diff_c_surface_narrowed_pin_matching_and_strict_rule1`:
     - Test `PIN-PIN-INHERITED` (`41126`+`6813` narrowed to `50121`+`218337`): accepts `(50121, 218337)`, `(50121, 6813)`, `(41126, 218337)`, and `(41126, 6813)` both with `effective_rxcuis` set and with `effective_rxcuis=None`.
     - Test `IN-PIN-INHERITED` (`1148495`+`17300` narrowed to `1148495`+`46043`): accepts both `PIN` and parent `IN`.
     - Test `PIN-PIN-INHERITED-PARTIAL`: accepts narrowed `(PIN_a, PIN_b)` and explicit `(PIN_a, IN_b)`, while **rejecting** upward `(IN_a, IN_b)` projection.
     - Test `IN-PIN-EXPLICIT` and `PIN-PIN-EXPLICIT`: **strictly rejects** upward `PIN -> IN` projection (preserving `trastuzumab` vs `trastuzumab deruxtecan` guard).
  4. `test_full_600_benchmark_zero_missing_surfaces_against_live_k2`:
     - Generate all 600 groups (`seed=42`, `n_negative=100`) and enrich via `QAEnricher`.
     - Assert `0` `DRUGBANK`-only synonyms sampled.
     - Assert every `GroundTruthInteraction` has `effective_rxcuis` populated.
     - When `../ddi-rag/output/K2/documents.jsonl` exists on disk, assert **`0` missing `doc_id`s** and **`0` missing interacting surface forms** across `Canonical`, `Synonym`, `Brand`, and `Product` (without rebuilding `K2`).

---

### Phase 6: Verification Gates, Benchmark Regeneration & Re-Evaluation
- [ ] **T6.1** — Run full verification suite in `evaluation-ddi-rag`:
  ```bash
  uv run pytest -v
  uv run ruff check .
  uv run pyright
  ```
- [ ] **T6.2** — Regenerate deterministic benchmark files:
  ```bash
  uv run evaluation-ddi-rag generate --output sampled_groups.json --seed 42
  uv run evaluation-ddi-rag build-qa-benchmark --out qa_benchmark.jsonl --seed 42 --n-negative 100
  ```
- [ ] **T6.3** — Archive pre-parity evaluation outputs (`outputs/` -> `outputs_pre_parity/`, `reports/` -> `reports_pre_parity/`) and re-run `scripts/run_phase_s5.sh` (Stages 1–6).
- [ ] **T6.4** — Audit updated `reports/comparative_report.md` against acceptance thresholds:
  - `kg_ddi` `Unresolved Entity Rate`: drops from `29.3%` -> **`< 2.0%`** (`0%` KB synonym misses).
  - `kg_ddi` `Lucky Negatives`: drops from `41` -> **`~0`**.
  - `kg_ddi` `PIN-PIN-INHERITED` `Pairwise F1`: recovers from `0.0000` -> aligned with `Evidence Recall`.
  - `hybrid_k2` `Brand` / `Product` `Evidence Recall`: zero `PRODUCT_CAP=10` omission artifacts.

---

## 3. File-Level Change Summary

| File | Phase | Change Type |
| :--- | :---: | :--- |
| `.env.example`, `.env` | 0, 1 | Add `BUILD_KNOWLEDGE_ONLY_RXNORM`, `ALIAS_CAP`, `PRODUCT_CAP`; point `HYBRID_RAG_K2_DOCS_PATH` to `../ddi-rag/output/K2/documents.jsonl` |
| `src/evaluation_ddi_rag/config.py` | 1 | Add `only_rxnorm`, `alias_cap`, `product_cap` to `DatasetConfig` + env parsers |
| `src/evaluation_ddi_rag/loaders/resolver.py` | 2 | Add `normalize_name`, `_is_rxnorm_source`; filter/cap `synonym_ref_concept` only (keep `synonym_ref_loader` unfiltered) |
| `src/evaluation_ddi_rag/loaders/concepts.py` | 3 | Compute exact K2 top-`product_cap` brand/product maps while keeping raw `brand_ref_concept`/`product_ref_concept` uncapped |
| `src/evaluation_ddi_rag/loaders/buffer.py` | 2, 3 | Wire `only_rxnorm`, `alias_cap`, `product_cap`; add `capped_brand_ref_concept` & `capped_product_ref_concept` fields |
| `src/evaluation_ddi_rag/stages/surface_assigner.py` | 3 | Read from `capped_brand_ref_concept` & `capped_product_ref_concept` in `get_single_brands()` / `get_single_products()` |
| `src/evaluation_ddi_rag/qa_builder/models.py` | 4 | Add backward-compatible `effective_rxcuis: tuple[str, str] | None = None` to `GroundTruthInteraction` |
| `src/evaluation_ddi_rag/qa_builder/enricher.py` | 4 | Persist `effective_rxcuis` in `QAEnricher.enrich_group()` |
| `src/evaluation_ddi_rag/evaluators/normalizer.py` | 4 | Support narrowed `PIN <-> IN` lattice matching on `*-INHERITED` types while enforcing strict Rule 1 on explicit `PIN` records |
| `tests/test_cli.py`, `tests/test_stage1_loaders.py`, `tests/test_stage2_fetchers.py` | 5 | Sync hardcoded `4166759` dataset counts & `RXNORM`-synonym assertion |
| `tests/test_knowledge_parity.py` | 5 | New regression test suite for `Diff A`, `Diff B`, `Diff C`, and live `K2` zero-missing-surface check |
