# Engineering Architecture & Remediation Plan: Knowledge-Base Surface Parity & Scorer Alignment (`Diff A`, `Diff B`, & `Diff C`)

| Metadata | Details |
| :--- | :--- |
| **Target Repository** | `dhanarkusuma/evaluation-ddi-rag` (`v0.2.0` -> `v0.2.1`) |
| **Aligned Upstream Repos** | `../kg-ddi-qa` (Neo4j KG, `BUILD_KNOWLEDGE_ONLY_RXNORM=true`, `ALIAS_CAP=10`) & `../ddi-rag` (Hybrid `K2`, `BUILD_KNOWLEDGE_ONLY_RXNORM=true`, `ALIAS_CAP=10`, `PRODUCT_CAP=10`) |
| **Dataset Baseline** | `ddi-qa-dataset` commit `4166759` (`14,718` IN, `3,688` PIN, `1,958` RXNORM Synonyms, `5,104` Brands, `9,686` Products, `133,455` resolved DDI pairs / `160,235` total consolidated DDI pairs) |
| **Scope** | **Diff A** (Synonym Provenance Filtering & Alias Cap Parity), **Diff B** (Exact K2 Product/Brand Cap Parity), **Diff C** (Surface-Narrowed `IN -> PIN` Pair Matching in `QAEnricher` & `DrugNormalizer`), + Dataset `4166759` Test Synchronization |
| **Related Companion Plan** | `kg_adjustment.md` — **Diff D** (Exposing DDInter ATC Categories in `kg-ddi-qa` `ContextBuilder`, scoped strictly to `../kg-ddi-qa`) |
| **Status** | Architecture Validated Against Live Codebases & Empirical Simulation — Ready for Implementation |

---

## 1. Executive Summary & Root-Cause Diagnosis

A cross-repository audit of `evaluation-ddi-rag`, `../kg-ddi-qa`, and `../ddi-rag` verified that all three systems achieve **100% canonical entity parity** on the core pharmacological backbone (`133,455` resolved RxCUI-to-RxCUI DDI pairs from `184,246` DDInter 2.0 rows; `0` set difference; 8/8 identical SHA-256 entity-set hashes once `../ddi-rag/datasets` is synced to commit `4166759`).

However, **three systematic defects inside `evaluation-ddi-rag` (`Diff A`, `Diff B`, and `Diff C`)** distort comparative evaluation between Hybrid RAG (`ddi-rag` `K2`) and Knowledge Graph RAG (`kg-ddi-qa`):

### 1.1 `Diff A` (Critical Confounder — Systematic `kg-ddi-qa` Entity-Linking Penalty)
- **Root Cause:** Both `kg-ddi-qa` (`src/ddi_qa/knowledge_graph/entity_resolution.py`) and `ddi-rag` (`src/ddi_rag/document_build/resolver.py`) are built with `BUILD_KNOWLEDGE_ONLY_RXNORM=true` and `ALIAS_CAP=10`. While both systems use the full alias pool (`RXNORM` + `DRUGBANK`) strictly for *build-time* DDInter participant resolution, **only `1,958` `RXNORM`-sourced aliases** (`1,836` IN + `122` PIN) are ingested as `:Synonym` nodes in Neo4j and emitted into `aliases:` clauses in `K0`/`K1`/`K2` documents.
- **Mismatch in `evaluation-ddi-rag`:** `load_synonyms()` in `src/evaluation_ddi_rag/loaders/resolver.py` loads **all `20,764` aliases** (`RXNORM` + `DRUGBANK`, including multi-line IUPAC chemical strings and foreign-language INN names such as `ceritinibum` and `oxaprozina`) into `KnowledgeBuffer.synonym_ref_concept` without provenance filtering or capping.
- **Measured Impact on Live 600-Query Benchmark (`qa_benchmark.jsonl`):**
  - **`210 / 217` (`96.8%`)** of sampled `Synonym` entities are `DRUGBANK`-only strings absent from Neo4j `:Synonym` nodes and absent from `K2` document texts.
  - Across `outputs/retrieved_kg_ddi.jsonl`, **100% (`203 / 203`)** of Neo4j unresolved surface mentions are `Synonym` entities.
  - Stratified sensitivity breakdown proves the confounder:

| Benchmark Query Slice (`qa_benchmark.jsonl`) | Total (Pos / Neg) | `kg_ddi` Unresolved Rate | `kg_ddi` Pos. Sensitivity | `hybrid_k2_5_3` Pos. Sensitivity |
| :--- | :---: | :---: | :---: | :---: |
| Pure `Canonical` | `300` (`250` / `50`) | `1 / 300` (`0.3%`) | **`100.0%`** (`250/250`) | `95.6%` (`239/250`) |
| `Brand` / `Product` Only (No `Synonym`) | `121` (`113` / `8`) | `1 / 121` (`0.8%`) | **`97.3%`** (`110/113`) | `78.8%` (`89/113`) |
| Contains $\ge 1$ `Synonym` | `179` (`137` / `42`) | **`95.5%`** (`171/179`) | **`27.7%`** (`38/137`) | `81.8%` (`112/137`) |

  - Furthermore, `41` negative queries in `kg_ddi` were flagged as `LUCKY_NEGATIVE_ON_LINKING_MISS` directly because `DRUGBANK` synonyms failed exact-match linking in Neo4j.
  - Because **neither** RAG knowledge base contains those `DRUGBANK` strings, testing on them measures closed-book embedding leakage (`text-embedding-3-small`) vs. closed-world exact graph lookup—not RAG retrieval quality.

### 1.2 `Diff B` (Representation Asymmetry — `PRODUCT_CAP=10` Truncation in `ddi-rag` `K2`)
- **Root Cause:** `kg-ddi-qa` ingests all `5,104` `:Brand` and `9,686` `:Product` nodes into Neo4j without truncation. In contrast, `ddi-rag` (`ParticipantResolver.get_products_and_brands()`) sorts all linked brands and products (including multi-ingredient combinations and child PIN brands/products) alphabetically and truncates each concept's inlined list to **`PRODUCT_CAP=10`** (`171` concepts have `>10` brands; `367` concepts have `>10` products).
- **Measured Impact on Live 600-Query Benchmark:**
  - Across active DDI concepts (`1,606` RxCUIs), `SurfaceAssigner` selects from `2,464` single-ingredient brands and `5,245` single-ingredient products without cap awareness.
  - Only `84.3%` (`2,076 / 2,464`) of single-ingredient brands and `68.9%` (`3,612 / 5,245`) of single-ingredient products appear inside `ddi-rag`'s `K2` top-10 inlined window.
  - On the live `qa_benchmark.jsonl`, `23 / 343` (`6.7%`) Brand mentions and `13 / 75` (`17.3%`) Product mentions are truncated out of `K2` documents (`14` interacting Brands + `9` interacting Products even after fixing `Diff A`), while remaining 100% present in Neo4j.

#### Subtle Engineering Trap Discovered in `Diff B` Simulation
A naive fix—simply slicing `SurfaceAssigner`'s single-ingredient brand/product list to `[:10]` (`Strategy B1`)—**still fails on `10` interacting entities (`8` Brands + `2` Products)** in the 600-query benchmark.

**Why?** In `ddi-rag/src/ddi_rag/document_build/resolver.py:415-452`, `get_products_and_brands(concept, cap=10)`:
1. Aggregates **all** `BrandProductRecord` rows linked to `concept.rxcui` (plus all child `PIN` records if `concept` is an `IN`), **including multi-ingredient combination drugs**.
2. Deduplicates by `normalize_name(name)`, sorts by `s.lower()`, and slices `[:10]`.
3. For 5 active DDI substances (`folic acid`, `magnesium hydroxide`, `neomycin`, `potassium chloride`, `pseudoephedrine`), multi-ingredient combination brands alphabetically precede **every** single-ingredient brand—e.g., `pseudoephedrine`'s top-10 K2 brands are `A-Phedrin .. Bromfed DM` (all combinations), pushing single-ingredient `Sudafed` out of the top-10 window.
4. For `28` active DDI substances, multi-ingredient products similarly crowd out all single-ingredient products from the top-10 window.

### 1.3 `Diff C` (Critical Scorer Bug — Surface-Narrowed `IN -> PIN` False Rejection in `DrugNormalizer`)
- **Root Cause:** During benchmark enrichment (`QAEnricher._resolve_entity()` in `src/evaluation_ddi_rag/qa_builder/enricher.py:117-139`), when an `IN` entity is assigned a single-PIN commercial `Brand` or `Product` surface form (e.g., `IN` `41126` *fluticasone* assigned Brand `Fluticare` -> uniquely narrows to `PIN` `50121` *fluticasone propionate*; `IN` `6813` *methadone* assigned Brand `Diskets` -> uniquely narrows to `PIN` `218337` *methadone hydrochloride*):
  1. `QAEnricher` computes `resolution_type` using the narrowed `(eff_a, eff_b)` = `("218337", "50121")`, correctly labeling the interaction as `PIN-PIN-INHERITED` (or `IN-PIN-INHERITED`) and resolving `resolved_ddi_rxcuis = (("41126", "6813"),)`.
  2. **However**, `QAEnricher` persists ONLY `sampled_rxcuis = ("41126", "6813")` (the pre-narrowing `IN` pair) and `resolved_ddi_rxcuis = (("41126", "6813"),)` onto `GroundTruthInteraction`, **discarding `effective_rxcuis = ("218337", "50121")`**.
  3. At evaluation time, when a system accurately outputs the narrowed `PIN` name(s) shown in its context (e.g., `("fluticasone propionate", "methadone hydrochloride")` or mixed `("cetirizine hydrochloride", "methadone")`), `DrugNormalizer.normalize_pair()` resolves it to `("218337", "50121")` or `("203150", "6813")`.
  4. `DrugNormalizer.matches_ground_truth()` (`src/evaluation_ddi_rag/evaluators/normalizer.py:143-168`) checks ONLY `cand_set == frozenset(gt.sampled_rxcuis)` or `cand_set in gt.resolved_ddi_rxcuis`. Because **both** fields contain the `IN` RxCUIs (`"41126", "6813"`), the clinically valid `PIN` prediction is **rejected as BOTH a False Negative AND a False Positive (`HALLUCINATION / intra_query_fp`)**!
- **Measured Impact on Live 600-Query Evaluation (`reports/comparative_report.md`):**
  - Across all 600 queries, **`87` queries** (`103` ground-truth interactions) undergo surface-induced `IN -> PIN` narrowing.
  - **`15` completely valid predictions from `kg_ddi`** (`9` `IN-PIN-INHERITED` + **`6 / 6` `PIN-PIN-INHERITED`**) and **`1` valid prediction from `hybrid_k2_5_3`** were falsely rejected!
  - Out of all **`18`** `HALLUCINATION` errors reported for `kg_ddi` in `reports/comparative_report.md`, **`15 / 18` (`83.3%`) are pure scorer artifacts caused by `Diff C`**! (The remaining `3` — `q_0102`, `q_0103`, `q_0105` — are legitimate strict-Rule-1 rejections where `kg_ddi` also emitted parent `IN` `trastuzumab` alongside explicit `PIN` `trastuzumab deruxtecan` / `ado-trastuzumab emtansine`.)
  - Directly caused the anomalous `PIN-PIN-INHERITED` row in Table 7 of `comparative_report.md`: **`Evidence Recall = 100.0%` yet `Pairwise Recall = 0.0%` and `Pairwise F1 = 0.0000`**.

---

## 2. Senior AI Engineer Architectural Analysis & Design Decisions

### 2.1 `Diff A`: Strict Separation Between Build-Time Resolution and Sampling Surface Space
A core invariant must be preserved: **`ddi_loader` MUST retain all `133,455` resolved pairs.**
- In `src/evaluation_ddi_rag/loaders/resolver.py`, `load_synonyms()` produces two distinct tables:
  1. **`synonym_ref_loader: dict[str, str]`** — maps `alias -> rxcui` for resolving DDInter 2.0 `Drug_A`/`Drug_B` names. This **must remain unfiltered** (`RXNORM` + `DRUGBANK`, uncapped) to match build-time DDInter entity resolution in both `kg-ddi-qa` (`RxEntityBuilder` lines 225–245) and `ddi-rag` (`ParticipantResolver._load_synonyms` lines 248–256).
  2. **`synonym_ref_concept: dict[str, list[str]]`** — maps `rxcui -> list[alias]` for surface-form sampling (`SurfaceAssigner.get_synonyms()`). This **must apply the exact same knowledge-ingestion filter** as `kg-ddi-qa` and `ddi-rag`:
     - Filter provenance to `{"rxnorm", "rxnav_rxnorm"}` when `only_rxnorm=True`.
     - Canonicalize comparisons with shared `normalize_name()` (lowercase, collapse whitespace, strip trailing dots) to exclude aliases equal to the canonical name.
     - Sort deterministically by `normalize_name(s)` (matching `kg-ddi-qa` & `ddi-rag`) and truncate to `alias_cap` (`10` by default; `None` or `<= 0` = uncapped).
- **Verified Simulation Result:** Yields **`1,958` `(rxcui, normalized_alias)` pairs with `0` diff against `kg-ddi-qa` and `0` diff against `ddi-rag` (`Eval - KG = 0`, `KG - Eval = 0`)**.

### 2.2 `Diff B`: Exact K2-Window Parity Without Corrupting Resolution Tables
- **Decoupled Storage Invariant:** Keep `KnowledgeBuffer.brand_ref_concept` and `product_ref_concept` **100% complete and uncapped** so `DrugNormalizer`, `SurfaceLinkingIndex`, `DocumentLinker`, and `KGDDIAdapter` continue resolving any valid brand or product string in the corpus.
- Introduce two dedicated, immutable, capped surface-eligibility index maps on `KnowledgeBuffer`:
  - `capped_brand_ref_concept: dict[str, tuple[str, ...]]`
  - `capped_product_ref_concept: dict[str, tuple[str, ...]]`
- Replicate `ddi-rag`'s exact per-concept `PRODUCT_CAP=10` window (deduplicating over all products/brands per concept including child `PIN`s for `IN` concepts, sorting by `s.lower()`, slicing `[:product_cap]`), then intersect with `brand_ref_concept` / `product_ref_concept`.
- When `product_cap` is `None` (or `<= 0`), `capped_*_ref_concept` equals the uncapped `*_ref_concept`, enabling effortless ablation between controlled parity (`PRODUCT_CAP=10`) and architectural stress-testing (`PRODUCT_CAP=0`).
- **Verified Simulation Result:** Replicating this exact window yields **`0` mismatches across all `18,406` RxNorm concepts** against `ddi-rag`'s `ParticipantResolver.get_products_and_brands()`.

### 2.3 `Diff C`: Sound Lattice-Based Pair Matching Preserving Strict Rule 1 (No Upward `PIN -> IN` Projection)
We must fix `Diff C` **without weakening Rule 1** (prohibiting upward `PIN -> IN` substitution on explicit `PIN` records, such as `q_0102`, `q_0103`, `q_0105`).

Consider the two halves of the fix:
1. **Persist `effective_rxcuis` on `GroundTruthInteraction` (Backward-Compatible Optional Field):**
   - Add `effective_rxcuis: tuple[str, str] | None = None` to `GroundTruthInteraction` in `src/evaluation_ddi_rag/qa_builder/models.py` (defaulting to `None` when deserializing older `qa_benchmark.jsonl` files).
   - In `QAEnricher.enrich_group()`, store `effective_rxcuis = (min(eff_a, eff_b), max(eff_a, eff_b))` whenever surface narrowing occurs (`(eff_a, eff_b) != sampled_sorted`), or unconditionally for full provenance clarity.
   - Update `to_dict()` / `from_dict()` cleanly (emit `"effective_rxcuis"` when present; fall back to `None` on legacy JSONL).
2. **Valid Resolution-Set Matching in `DrugNormalizer.matches_ground_truth()`:**
   - **Rule A (Exact Match on `sampled_rxcuis`, `effective_rxcuis`, or `resolved_ddi_rxcuis`):** Always accepted.
   - **Rule B (Mixed Narrowed-Inherited Lattice for `*-INHERITED` Only):**
     - When `gt.resolution_type in ("IN-PIN-INHERITED", "PIN-PIN-INHERITED", "PIN-PIN-INHERITED-PARTIAL")`:
       - Every endpoint $i \in \{1, 2\}$ of the interaction has an admissible set of equivalent representations bounded between the queried/narrowed `PIN` and its resolved `IN` parent:
         - Specifically, if `gt.effective_rxcuis` is populated (`(eff_1, eff_2)`), allow any cross-product combination from `{eff_1, root_in(eff_1)} x {eff_2, root_in(eff_2)}` (which covers `(PIN_1, PIN_2)`, `(PIN_1, IN_2)`, `(IN_1, PIN_2)`, and `(IN_1, IN_2)` — matching e.g. `q_0456` where LLM outputs `("diphenhydramine hydrochloride", "hydromorphone")` = `(PIN_1, IN_2)`!).
         - **Backward-Compatibility Fallback for Legacy Benchmarks (`gt.effective_rxcuis is None`):** When `gt.resolution_type` is `IN-PIN-INHERITED` or `PIN-PIN-INHERITED`, check whether the candidate pair `(c_a, c_b)` projects via `root_in()` to the exact same root pair as `gt.resolved_ddi_rxcuis` (i.e., `{root_in(c_a), root_in(c_b)} == {root_in(r_a), root_in(r_b)}`) AND every `PIN` side of `(c_a, c_b)` does **not** possess a conflicting explicit DDI override with the other side (`self.fetcher.get_ddi(c_a, c_b)` resolves to the same parent `IN` record).
         - Wait — let's double-check `PIN-PIN-INHERITED-PARTIAL`! In `PIN-PIN-INHERITED-PARTIAL`, one side resolved via an explicit `IN-PIN` DDI (e.g., `(PIN_a, IN_b)`), NOT `(IN_a, IN_b)`. Therefore, for `PIN-PIN-INHERITED-PARTIAL`, we must **never** accept `(IN_a, IN_b)` (that would be an upward `PIN -> IN` projection on the explicit `PIN_a` side!). Instead, only accept endpoints in `{eff_a, res_a}` x `{eff_b, res_b}` where `res_a` / `res_b` come strictly from `gt.resolved_ddi_rxcuis`.
   - **Rule C (Strict Guard on Explicit `PIN` Records):**
     - When `gt.resolution_type in ("IN-PIN-EXPLICIT", "PIN-PIN-EXPLICIT")`:
       - Only accept exact `sampled_rxcuis`, `effective_rxcuis`, or `resolved_ddi_rxcuis`.
       - **Strictly reject** upward `PIN -> IN` projection (preserving `test_phase_s4_normalizer_pin_inheritance_stats_and_error_taxonomy` and correctly flagging `q_0102`, `q_0103`, `q_0105`).
   - **Rule D (Align `EvidenceScorer` & `ErrorTaxonomyClassifier` Automatically):**
     - Because `EvidenceScorer`, `QAScorer`, and `ErrorTaxonomyClassifier` all delegate pair matching to `DrugNormalizer.matches_ground_truth()` and `DrugNormalizer.align_pairs()`, fixing `DrugNormalizer` fixes all three layers consistently in one place!
     - Also check `DrugNormalizer.align_pairs()` Pass 1 vs Pass 2: Pass 1 checks exact `sampled_rxcuis` / `effective_rxcuis`, Pass 2 calls `self.matches_ground_truth(cand, gt)`. This guarantees deterministic 1-to-1 greedy alignment with zero double-matching.

### 2.4 Empirical Verification Summary (`Diff A` + `Diff B` + `Diff C`)

#### Benchmark Surface Coverage Simulation (`seed=42`, `n_negative=100`, `4166759` dataset):
| Configuration | `Canonical` | `Synonym` | `Brand` | `Product` | Missing in `kg-ddi-qa` (Neo4j) | Missing Interacting Surface in `ddi-rag` (`K2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Current `qa_benchmark.jsonl`)** | `885` | `217` | `343` | `75` | **`210`** (`210` Syn) | **`167`** (`143` Syn, `16` Brand, `8` Prod) |
| **Fix `Diff A` only** (`only_rxnorm=True`, `alias_cap=10`) | `885` | `31` | `502` | `102` | **`0`** (`0%`) | **`23`** (`0` Syn, `14` Brand, `9` Prod) |
| **Fix `Diff A` + Naive `B1`** (single-ingredient `[:10]`) | `885` | `29` | `514` | `92` | **`0`** (`0%`) | **`10`** (`0` Syn, `8` Brand, `2` Prod) |
| **Fix `Diff A` + Exact `B2`** (`K2` window `PRODUCT_CAP=10`) | `885` | `37` | `505` | `93` | **`0`** (`0%`) | **`0`** (`0` Syn, `0` Brand, `0` Prod) |

#### Scorer Impact Verification (`Diff C` on Live `outputs/qa_kg_ddi.jsonl`):
- Recovers all **`15`** falsely rejected valid predictions (`9` `IN-PIN-INHERITED` + `6` `PIN-PIN-INHERITED`).
- Reduces `kg_ddi` reported `HALLUCINATION` count from `18` down to the **`3`** genuine upward-projection cases (`q_0102`, `q_0103`, `q_0105`).
- Fixes `PIN-PIN-INHERITED` `Pairwise Recall` from `0.0%` -> **`100.0%`** (consistent with `Evidence Recall = 100.0%`).

---

## 3. Detailed Technical Implementation Plan

### Phase 0: Pre-Flight Verification (ZERO Paid K2 Rebuild Needed!)
- **Do NOT re-embed `../ddi-rag/output/K2` (`$0` embedding cost!):**
  - The existing `../ddi-rag/output/K2` corpus (built on `2026-11-29` with `only_rxnorm: true`, `alias_cap: 10`, `product_cap: 10`, `160,235` documents) already has **100% identical `doc_id`s, `resolved_rxcuis`, and `133,455` resolved DDI pairs** as dataset commit `4166759`.
  - The only difference between `f569477` and `4166759` inside `K2` is 3 newly added child PIN names (`aflibercept-jbvf`, `bevacizumab-vikg`, `desmopressin acetate trihydrate`) appended to the `precise forms:` parenthetical of `268 / 160,235` documents (`0.16%`), and **`0` of those 3 PINs appear anywhere in the 600-query benchmark (`Missing doc_ids: 0`, `Missing interacting surfaces: 0`)**.
- **Required Zero-Cost Action in `evaluation-ddi-rag`:**
  - Verify `HYBRID_RAG_K2_DOCS_PATH` in `evaluation-ddi-rag/.env` points to **`../ddi-rag/output/K2/documents.jsonl`** (the fresh Nov 29 build with `only_rxnorm=true`), rather than the stale Nov 11 local copy at `evaluation-ddi-rag/output/K2/documents.jsonl` (or copy/symlink `../ddi-rag/output/K2` into `evaluation-ddi-rag/output/K2` at zero cost).
- **Verify `../kg-ddi-qa` Neo4j live state** matches commit `4166759`:
  - Confirm node counts: `14,718` RxNorm `:Ingredient`, `325` DDInter `:Ingredient`, `3,688` `:PreciseIngredient`, `1,958` `:Synonym`, `5,104` `:Brand`, `9,686` `:Product`, `160,235` `:DDI`.

---

### Phase 1: Configuration Layer (`evaluation-ddi-rag`)
**Files:**
- `src/evaluation_ddi_rag/config.py`
- `.env.example` & `.env`

**Changes:**
1. Extend `DatasetConfig` with backward-compatible knowledge-parity fields (matching `kg-ddi-qa` and `ddi-rag` env var names):
   - `only_rxnorm: bool = True` (`BUILD_KNOWLEDGE_ONLY_RXNORM`, default `"true"`)
   - `alias_cap: int | None = 10` (`ALIAS_CAP`, default `"10"`; `<= 0` maps to `None`)
   - `product_cap: int | None = 10` (`PRODUCT_CAP`, default `"10"`; `<= 0` maps to `None`)
2. Validate non-negative values in `__post_init__` and parse booleans strictly (`"true"`, `"1"`, `"yes"` case-insensitively).
3. Document `BUILD_KNOWLEDGE_ONLY_RXNORM`, `ALIAS_CAP`, and `PRODUCT_CAP` in `.env.example` and `.env`.

---

### Phase 2: Fix `Diff A` — Synonym Provenance Filtering & Alias Capping
**Files:**
- `src/evaluation_ddi_rag/loaders/resolver.py`
- `src/evaluation_ddi_rag/loaders/buffer.py`

**Changes:**
1. Add deterministic `normalize_name(name: str | None) -> str` helper in `loaders/resolver.py` aligned verbatim with `kg-ddi-qa` (`normalization.py`) and `ddi-rag` (`resolver.py`).
2. Add `_is_rxnorm_source(source: str) -> bool` helper matching `{"rxnorm", "rxnav_rxnorm"}` (case-insensitive).
3. Update `load_synonyms()` and `load_resolver_buffer()` to accept `only_rxnorm: bool = True` and `alias_cap: int | None = 10`:
   - Keep `synonym_ref_loader` **unfiltered** (`RXNORM` + `DRUGBANK`, uncapped) so `ddi_loader` resolves all `133,455` pairs identically.
   - Filter `synonym_ref_concept` by `_is_rxnorm_source` (when `only_rxnorm=True`), skip unknown RxCUIs, exclude aliases matching `normalize_name(canonical_name)`, deduplicate by `normalize_name`, sort by `normalize_name(s)` (tie-break `s.lower()`), and slice `[:alias_cap]`.
4. Wire `config.only_rxnorm` and `config.alias_cap` inside `KnowledgeBuffer.from_config(config)`.

---

### Phase 3: Fix `Diff B` — Exact `PRODUCT_CAP` Surface Parity Alignment
**Files:**
- `src/evaluation_ddi_rag/loaders/concepts.py`
- `src/evaluation_ddi_rag/loaders/buffer.py`
- `src/evaluation_ddi_rag/stages/surface_assigner.py`

**Changes:**
1. Keep `brand_ref_concept` and `product_ref_concept` on `KnowledgeBuffer` **uncapped** to protect `DrugNormalizer`, `SurfaceLinkingIndex`, `DocumentLinker`, and `KGDDIAdapter`.
2. Add `capped_brand_ref_concept: dict[str, tuple[str, ...]]` and `capped_product_ref_concept: dict[str, tuple[str, ...]]` to `KnowledgeBuffer`.
3. In `loaders/concepts.py`, compute the exact per-concept `K2` top-`product_cap` window (deduplicating valid `rx_norm_brand_products.csv` rows by `product_rxcui`, aggregating child `PIN` records onto parent `IN` concepts, deduplicating by `normalize_name`, sorting by `s.lower()`, slicing `[:product_cap]`), then intersect with `brand_ref_concept` and `product_ref_concept`.
4. Update `SurfaceAssigner.get_single_brands(rxcui)` and `get_single_products(rxcui)` to read from `self.buffer.capped_brand_ref_concept` and `self.buffer.capped_product_ref_concept` (which transparently equal the uncapped maps when `product_cap is None`).

---

### Phase 4: Fix `Diff C` — Surface-Narrowed `IN -> PIN` Pair Matching in `QAEnricher` & `DrugNormalizer`
**Files:**
- `src/evaluation_ddi_rag/qa_builder/models.py`
- `src/evaluation_ddi_rag/qa_builder/enricher.py`
- `src/evaluation_ddi_rag/evaluators/normalizer.py`

**Changes:**
1. **`GroundTruthInteraction` (`qa_builder/models.py`):**
   - Add optional field `effective_rxcuis: tuple[str, str] | None = None` (default `None` for 100% backward compatibility with existing JSONL files and unit tests).
   - Serialize `"effective_rxcuis": list(self.effective_rxcuis)` in `to_dict()` when not `None`, and parse canonically sorted `(min, max)` tuple in `from_dict()`.
2. **`QAEnricher.enrich_group()` (`qa_builder/enricher.py`):**
   - Compute `effective_sorted = (eff_a, eff_b) if eff_a < eff_b else (eff_b, eff_a)`.
   - Pass `effective_rxcuis=effective_sorted` into `GroundTruthInteraction(...)`.
3. **`DrugNormalizer.matches_ground_truth()` & `align_pairs()` (`evaluators/normalizer.py`):**
   - Accept exact match against `gt.sampled_rxcuis`, `gt.effective_rxcuis` (if set), or any pair in `gt.resolved_ddi_rxcuis`.
   - For inherited resolution types ONLY:
     - **`IN-PIN-INHERITED` / `PIN-PIN-INHERITED`:** Build admissible endpoint sets using `gt.effective_rxcuis` (if present) and `gt.resolved_ddi_rxcuis`:
       - If `gt.effective_rxcuis` is present (`(e_a, e_b)`), accept any pair `(c_1, c_2)` matching the cross-product `{e_a, root_in(e_a)} x {e_b, root_in(e_b)}` (order-invariant).
       - If `gt.effective_rxcuis` is `None` (legacy benchmark JSONL), accept `(c_1, c_2)` iff `{root_in(c_1), root_in(c_2)} == {root_in(r_a), root_in(r_b)}` for a resolved parent pair `(r_a, r_b)` in `gt.resolved_ddi_rxcuis` **and** neither `c_1` nor `c_2` is an unrelated sibling `PIN` with a different explicit DDI override (verified via `resolve_ddi_pair_keys(self.fetcher, c_1, c_2)` resolving to `gt.resolved_ddi_rxcuis`).
     - **`PIN-PIN-INHERITED-PARTIAL`:** For each resolved pair `(r_a, r_b)` in `gt.resolved_ddi_rxcuis` (where one endpoint is an explicit `PIN` and the other is an inherited parent `IN`), only allow `PIN <-> IN` relaxation on the **inherited** endpoint—never allow upward `PIN -> IN` substitution on the explicit `PIN` endpoint!
   - For **`IN-PIN-EXPLICIT` / `PIN-PIN-EXPLICIT`:** Strictly enforce exact matching on `sampled_rxcuis`, `effective_rxcuis`, or `resolved_ddi_rxcuis` (zero upward `PIN -> IN` projection).
   - In `align_pairs()`, Pass 1 matches exact `sampled_rxcuis` or `effective_rxcuis`, and Pass 2 delegates to `matches_ground_truth()`.

---

### Phase 5: Synchronize Dataset `4166759` Test Assertions & Add Comprehensive Regression Suite
1. **Update 4 stale hardcoded dataset-count assertions (`f569477` -> `4166759`):**
   - `tests/test_cli.py::test_cli_summary_json`: `pin_substances` `3659 -> 3688`, `total_substances` `18377 -> 18406`.
   - `tests/test_stage1_loaders.py::test_substance_loader_counts`: `3_659 -> 3_688`, `18_377 -> 18_406`.
   - `tests/test_stage1_loaders.py::test_knowledge_buffer_immutable_tuples_and_pure_rxnorm_ref`: `len(precise_ref_concept)` `2_480 -> 2_496`; verify `synonym_ref_concept` tuple immutability on a verified `RXNORM`-synonym RxCUI.
   - `tests/test_stage2_fetchers.py::test_fetcher_substance_pools_and_separation`: `non_participants` `16_771 -> 16_800`.
2. **Add `tests/test_knowledge_parity.py` covering `Diff A`, `Diff B`, and `Diff C`:**
   - `test_diff_a_synonym_only_rxnorm_and_alias_cap`: verify `1,958` RXNORM synonyms, `0` DRUGBANK-only aliases in `synonym_ref_concept`, unchanged `133,455` `ddi_loader` pairs, and uncapped toggle (`only_rxnorm=False, alias_cap=None`).
   - `test_diff_b_product_cap_exact_k2_window_parity`: verify exact `K2` top-10 window alignment (including multi-ingredient crowding on `pseudoephedrine` `8896` & `folic acid` `4511`), uncapped `brand_ref_concept`/`product_ref_concept` preservation, and `product_cap=None` toggle.
   - `test_diff_c_surface_narrowed_pin_matching_and_strict_rule1`:
     - Verify `PIN-PIN-INHERITED` (e.g., `Fluticare` + `Diskets` -> `fluticasone propionate` + `methadone hydrochloride`, and mixed `PIN`+`IN` `cetirizine hydrochloride` + `methadone`) matches cleanly both with `effective_rxcuis` populated and in legacy `effective_rxcuis=None` mode.
     - Verify `IN-PIN-INHERITED` with surface-narrowed `Brand` (e.g., `q_0306` `alfuzosin hydrochloride` + `crizotinib`) matches cleanly.
     - Verify `PIN-PIN-INHERITED-PARTIAL` accepts the narrowed `PIN-PIN` and explicit `IN-PIN`, while **rejecting** upward `(IN, IN)` projection.
     - Verify `IN-PIN-EXPLICIT` and `PIN-PIN-EXPLICIT` (e.g., `trastuzumab deruxtecan` vs. `trastuzumab`) **strictly reject** upward `PIN -> IN` projection.
   - `test_full_600_benchmark_zero_missing_surfaces_in_kg_and_k2`: generate full 600-query benchmark (`seed=42`, `n_negative=100`) and assert `0` missing entities in Neo4j vocabulary and `0` missing interacting surfaces in `../ddi-rag/output/K2/documents.jsonl` (`0` rebuild required).

---

### Phase 6: Verification Gates & Re-Evaluation
1. Run `uv run pytest -v`, `uv run ruff check .`, and `uv run pyright` — all must exit `0`.
2. Regenerate `sampled_groups.json` and `qa_benchmark.jsonl` (`seed=42`, `n_negative=100`).
3. Archive old `outputs/` and `reports/`, re-run comparative evaluation (`scripts/run_phase_s5.sh`), and verify:
   - `kg_ddi` `Unresolved Entity Rate` drops from `29.3%` -> `< 2%` (`0%` KB synonym misses).
   - `kg_ddi` `Lucky Negatives` drops from `41` -> `~0`.
   - `kg_ddi` `PIN-PIN-INHERITED` `Pairwise F1` recovers from `0.0000` -> parity with `Evidence Recall`.
   - `hybrid_k2` `Brand`/`Product` `Evidence Recall` reflects genuine retrieval/reranking quality without `PRODUCT_CAP=10` omission artifacts.

---

## 4. Risk Analysis & Mitigations

| Risk | Severity | Mitigation |
| :--- | :---: | :--- |
| **Reduced `Synonym` sample count (`217 -> 37`)** after `only_rxnorm=True` | Medium | Empirically verified via full 600-query simulation: `37` Synonym entities are cleanly sampled without starving any stage/topology quota, and 100% exist in both Neo4j and `K2`. |
| **Weakening Rule 1 (Zero Upward `PIN -> IN` Projection)** while fixing `Diff C` | High | Explicitly gated by `gt.resolution_type`: relaxation applies **only** to inherited endpoints of `*-INHERITED` records; `IN-PIN-EXPLICIT`, `PIN-PIN-EXPLICIT`, and the explicit side of `PIN-PIN-INHERITED-PARTIAL` remain strictly protected with dedicated negative unit tests. |
| **Breaking `DrugNormalizer` / `DocumentLinker` surface lookups** via in-place brand/product truncation | High | Keep `brand_ref_concept` and `product_ref_concept` 100% uncapped; expose separate `capped_brand_ref_concept` / `capped_product_ref_concept` exclusively to `SurfaceAssigner`. |
| **Breaking `ddi_loader` (`133,455` pairs)** via synonym filtering | High | Only filter `synonym_ref_concept`; leave `synonym_ref_loader` unfiltered so build-time DDInter resolution stays 100% identical to `kg-ddi-qa` and `ddi-rag`. |
| **Backward compatibility with cached `qa_benchmark.jsonl`** | Medium | `effective_rxcuis` defaults to `None` in `GroundTruthInteraction.from_dict()`, and `DrugNormalizer.matches_ground_truth()` handles both `effective_rxcuis != None` and `effective_rxcuis is None` seamlessly. |

---

## 5. Out-of-Scope Cross-Repository Companion Work
- **`Diff D` (Exposing DDInter ATC Categories in `kg-ddi-qa` `ContextBuilder`):** Because this change lives strictly inside `../kg-ddi-qa` (and requires zero Neo4j schema migration since `d.source_dataset` is already ingested and returned by `DDIRepository`), it is documented separately in [`kg_adjustment.md`](./kg_adjustment.md).
