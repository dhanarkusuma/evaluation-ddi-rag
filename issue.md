# Stage-Level Development Plan — Hybrid RAG Evaluation Dataset Generator (`K0`, `K1`, `K2`)

This document defines the **stage-level engineering roadmap** for implementing the **Hybrid RAG Evaluation Dataset Generator** based on the architecture specified in [Issue #1](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/1) (`adjust_plan.md` & `dataset_loader.md`).

> [!NOTE]
> **Scope & Granularity:** This roadmap is structured at the **Stage Level** (`Stage 0` through `Stage 5`) focusing exclusively on **Dataset Generation** (`hybrid_eval_dataset.json`) for downstream `MRR`, `Recall@K`, and `Precision@K` retrieval evaluation. Granular checklist items and separate evaluation methodology specifications will be provided in a subsequent phase.

---

## Stage Progression Overview

```mermaid
flowchart LR
    S0["Stage 0<br/>Foundation &<br/>Domain Contracts"]
    S1["Stage 1<br/>Stage Loader<br/>(KnowledgeBuffer)"]
    S2["Stage 2<br/>DDI Fetcher<br/>(pos_builder & neg_builder)"]
    S3["Stage 3<br/>Sampling Construction<br/>(Nodes B, C, D, E, F)"]
    S4["Stage 4<br/>Query & Answer Gen<br/>(Nodes G & H)"]
    S5["Stage 5<br/>Pipeline Orchestration<br/>& Dataset Export"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5
```

| Stage | Architecture Component | Target Modules (`src/evaluation_ddi_rag/`) | Primary Deliverable |
| :--- | :--- | :--- | :--- |
| **Stage 0** | Foundation & Domain Contracts | `config.py`, `models.py` | Environment configuration loader & typed JSON schema dataclasses |
| **Stage 1** | Stage Loader (`KnowledgeBuffer`) | `loaders/resolver.py`, `loaders/concepts.py`, `loaders/ddi.py`, `loaders/buffer.py` | In-memory buffer of all 7 loaders supporting `IN` and `PIN` origin RxCUIs (`133,455` DDI pairs) |
| **Stage 2** | DDI Fetcher (`pos_builder` & `neg_builder`) | `fetchers/positive.py`, `fetchers/negative.py` | Positive `IN–IN`/`IN–PIN`/`PIN–PIN` graph index & family-safe negative pair/triplet generator |
| **Stage 3** | Sampling Construction (`Nodes B–F`) | `samplers/one_interaction.py`, `samplers/chained.py`, `samplers/negative.py`, `samplers/mixed.py`, `samplers/high_level.py` | Topological subgraphs (`B, C, D`) and counterfactual lexical surface projections (`E, F`) |
| **Stage 4** | Query & Answer Generation (`Nodes G–H`) | `generators/query_gen.py`, `generators/answer_gen.py` | Surface-preserving natural clinical queries & deterministic ground-truth answers |
| **Stage 5** | Pipeline & Dataset Export CLI | `pipeline.py`, `cli.py` | Reproducible end-to-end generation of `hybrid_eval_dataset.json` with invariant verification |

---

## Stage 0: Project Foundation, Configuration & Domain Contracts

### Objective
Establish the configuration layer, deterministic random-seed management, and immutable data contracts that bind all downstream loader, fetcher, sampler, and generator stages.

### Target Modules
- `src/evaluation_ddi_rag/config.py`
- `src/evaluation_ddi_rag/models.py`

### Core Engineering Design
1. **Environment & Path Configuration (`config.py`):**
   - Load and validate the 6 dataset source paths defined in `.env`:
     - `DDI_INTER_DATASET=datasets/ddinter2.0`
     - `RXNORM_INGREDIENTS=datasets/rxnorm/rx_norm_ingredients.csv`
     - `RXNORM_PRECISE_INGREDIENT=datasets/rxnorm/rx_norm_normalize_precise_ingredients.csv`
     - `RXNORM_INGREDIENT_SYNONYMS=datasets/rxnorm/rx_norm_ingredient_synonyms.csv`
     - `RXNORM_PRECISE_INGREDIENT_SYNONYMS=datasets/rxnorm/rx_norm_precise_ingredients_synonyms.csv`
     - `RXNORM_BRAND_PRODUCTS=datasets/rxnorm/rx_norm_brand_products.csv`
   - Define the DDInter category lookup mapping (`code A, B, D, H, L, P, R, V` → full clinical category description) and sampling parameters (`random_seed`, sample counts per tier).
2. **Domain & Schema Data Models (`models.py`):**
   - `CategorySeverity(source_code, category, severity)` where `severity` $\in \lbrace \text{"Major"}, \text{"Moderate"}, \text{"Minor"}, \text{"Unknown"} \rbrace$.
   - `EvalEntity(canonical_name, rxcui, surface_form, entity_type)` where `rxcui` stores the origin `IN` or `PIN` RxCUI and `entity_type` $\in \lbrace \text{"Canonical"}, \text{"PreciseIngredient"}, \text{"Synonym"}, \text{"Brand"}, \text{"Product"} \rbrace$.
   - `InteractionFact(category, severity)` and `RequiredInteraction(pair, interactions)`.
   - `EvalSampleRecord(query_id, base_group_id, sampling_type, query, entities, required_interactions, non_interacting_pairs, expected_has_interaction, reference_answer)`.

### Stage Exit Invariants
- All `.env` dataset paths resolve to readable files/directories on startup.
- `EvalSampleRecord` serializes directly to the target `hybrid_eval_dataset.json` schema.

---

## Stage 1: Stage Loader — In-Memory `KnowledgeBuffer` (`IN` & `PIN` Aware)

### Objective
Load all RxNorm and DDInter 2.0 files into an in-memory `KnowledgeBuffer` containing the 7 core loader structures defined in `dataset_loader.md`, preserving both `INGREDIENT` (`IN`) and `PRECISE_INGREDIENT` (`PIN`) origin RxCUIs.

### Target Modules
- `src/evaluation_ddi_rag/loaders/resolver.py`
- `src/evaluation_ddi_rag/loaders/concepts.py`
- `src/evaluation_ddi_rag/loaders/ddi.py`
- `src/evaluation_ddi_rag/loaders/buffer.py`

### Core Engineering Design
1. **`rxcui_substance_resolver` (`dict[str, str]`):**
   - Reads `RXNORM_INGREDIENTS` (`14,718` `IN` rows) and `RXNORM_PRECISE_INGREDIENT` (`3,659` `PIN` rows).
   - Maps lowercased concept name (`IN` or `PIN`) → its **origin `rxcui`** (`IN` takes precedence if an identical string exists in both).
   - Also tracks `rxcui_to_name: dict[str, str]`, `rxcui_to_tty: dict[str, Literal["IN", "PIN"]]`, and parent ingredient projection `pin_to_in_rxcui: dict[str, str]` (`rxcui -> rxcui_ingredient`).
2. **`synonym_ref_loader` (`dict[str, str]`):**
   - Reads `RXNORM_INGREDIENT_SYNONYMS` and `RXNORM_PRECISE_INGREDIENT_SYNONYMS` (parsing `aliases` via `ast.literal_eval`).
   - Maps lowercased synonym (`IN` or `PIN`) → its **origin `rxcui`** (`IN` RxCUI for ingredient synonyms, `PIN` RxCUI for precise ingredient synonyms).
   - Builds reverse lookup `synonym_ref_concept: dict[str, list[str]]` (`origin_rxcui -> list[alias]`) for surface-form sampling.
3. **`substance_loader` / `ingredient_loader` (`set[str]`):**
   - Union of all `IN` RxCUIs (`14,718`) and `PIN` RxCUIs (`3,659`), yielding `18,377` total substance RxCUIs for pairwise negative subtraction.
4. **`precise_ref_concept` (`dict[str, list[str]]`):**
   - Maps parent `IN` `rxcui` (`rxcui_ingredient`) → `list[str]` of `PIN` surface forms (and `in_to_pin_rxcuis: dict[str, list[str]]`) from `RXNORM_PRECISE_INGREDIENT`.
5. **`brand_ref_concept` (`dict[str, list[str]]`):**
   - Keyed by **both `IN` and `PIN` RxCUIs** from `RXNORM_BRAND_PRODUCTS`.
   - Applies the **Homogeneous Single-Substance Brand Filter**: a brand is included if and only if all products mapped under that brand share the exact same single active ingredient (`nunique(in_set) == 1` and `len(in_set) == 1`, regardless of product count or dosage strengths).
   - Maps `in_rxcui -> list[brand_name]` (`4,034` single-`IN` brands) and, when all products under the brand also share a single homogeneous `PIN` (`nunique(pin_set) == 1` and `len(pin_set) == 1`), maps `pin_rxcui -> list[brand_name]` (`1,204` single-`PIN` brands).
6. **`product_ref_concept` (`dict[str, list[str]]`):**
   - Keyed by **both `IN` and `PIN` RxCUIs** from `RXNORM_BRAND_PRODUCTS` for single-substance products (`len(in_set) == 1`).
7. **`ddi_loader` (`dict[tuple[str, str], list[CategorySeverity]]`):**
   - Reads `ddinter_downloads_code_{A,B,D,H,L,P,R,V}.csv`.
   - Resolves `Drug_A` and `Drug_B` via `rxcui_substance_resolver` first, falling back to `synonym_ref_loader`.
   - Stores canonically ordered tuple keys `(min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))` across all three combinations:
     - **`IN ↔ IN`:** `129,310` pairs
     - **`IN ↔ PIN`:** `4,121` pairs
     - **`PIN ↔ PIN`:** `24` pairs
   - Explicitly retains all recorded severities (`"Major"`, `"Moderate"`, `"Minor"`, and `"Unknown"`).

### Stage Exit Invariants
- `ddi_loader` resolves `184,246` DDInter rows into `133,455` unique `(rxcui_a, rxcui_b)` pairs across `1,606` distinct substance nodes (`1,554` `IN` and `52` `PIN`).
- Zero `"Unknown"` severity records are dropped, and zero multi-ingredient combination brands leak into `brand_ref_concept`.

---

## Stage 2: DDI Fetcher — Positive & Negative Dataset Builders

### Objective
Build the graph indexing and querying layer (`pos_builder` and `neg_builder`) over `KnowledgeBuffer`, handling `IN–IN`, `IN–PIN`, and `PIN–PIN` relationships cleanly for both positive subgraphs and family-safe negative pairs.

### Target Modules
- `src/evaluation_ddi_rag/fetchers/positive.py`
- `src/evaluation_ddi_rag/fetchers/negative.py`

### Core Engineering Design
1. **Base Ingredient Projection & Substance Family Index:**
   - For any substance $u \in V_{\text{IN}} \cup V_{\text{PIN}}$, define its base ingredient projection $\pi(u) = \text{parent}_{\text{IN}}(u)$ if $u \in V_{\text{PIN}}$ (from `pin_to_in_rxcui[u]`) else $u$, and its substance family $\mathcal{F}(u) = \lbrace x \in V_{\text{IN}} \cup V_{\text{PIN}} \mid \pi(x) = \pi(u) \rbrace$.
2. **`pos_builder` (`PositiveDDIFetcher`):**
   - Indexes all $\lvert E_{\text{ddi}} \rvert = 133,455$ edges from `ddi_loader` (`IN–IN`, `IN–PIN`, `PIN–PIN`), including all `"Major"`, `"Moderate"`, `"Minor"`, and `"Unknown"` severities.
   - Provides `get_ddi(u, v)` supporting direct `(u, v)` lookup in `ddi_loader` as well as `IN–PIN` family cross-resolution $(\pi(u), \pi(v))$ when an `IN` drug is expressed via one of its non-conflicting `PIN` salt forms.
   - Computes an **Entity Surface Availability Profile** for every node $u \in V_{\text{ddi}}$ across `brand_ref_concept[u]`, `product_ref_concept[u]`, `precise_ref_concept[u]`, and `synonym_ref_concept[u]`.
3. **`neg_builder` (`NegativeDDIFetcher`):**
   - Samples from in-vocabulary substances $u \in V_{\text{ddi}}$ with $\deg(u) \ge 1$ in `substance_loader` (`IN` $\cup$ `PIN`).
   - Enforces the **Family-Safe DDI Subtraction Rule**: a candidate pair $(u, w)$ is accepted as non-interacting if and only if $\pi(u) \neq \pi(w)$ (no self-pairing between an `IN` and its own `PIN`) AND $\forall x \in \mathcal{F}(u), \forall y \in \mathcal{F}(w) : (x, y) \notin E_{\text{ddi}}$ (no interaction exists between any `IN`/`PIN` family members in `ddi_loader`, including `"Unknown"` severity pairs).
   - Provides samplers for **2-Hop Hard Negative Pairs** $(N = 2)$ and **Safe Multi-Drug Regimens** $(N = 3)$.

### Stage Exit Invariants
- Every negative pair $(u, w)$ produced by `neg_builder` has zero interaction overlap across the full Cartesian family product $\mathcal{F}(u) \times \mathcal{F}(w)$ in `ddi_loader`.
- `"Unknown"` severity pairs in `ddi_loader` are strictly treated as positive interactions and never sampled as negative pairs.

---

## Stage 3: Sampling Construction — Topological & Lexical Progression (`Nodes B–F`)

### Objective
Construct stratified drug subgraphs across topological tiers (`B`: One Interaction, `C`: Chained Interaction, `D`: Negative Sampling) and project positive topologies into counterfactual lexical surface tiers (`E`: Mixed Complexity, `F`: High-Level Full Brand/Alias).

### Target Modules
- `src/evaluation_ddi_rag/samplers/one_interaction.py` (Node `B`)
- `src/evaluation_ddi_rag/samplers/chained.py` (Node `C`)
- `src/evaluation_ddi_rag/samplers/negative.py` (Node `D`)
- `src/evaluation_ddi_rag/samplers/mixed.py` (Node `E`)
- `src/evaluation_ddi_rag/samplers/high_level.py` (Node `F`)

### Core Engineering Design
1. **Node `B` — One Interaction Sampling (`one_interaction`):**
   - Samples $N = 2$ interacting pairs from `pos_builder` across `IN–IN`, `IN–PIN`, and `PIN–PIN` combinations and severity levels (`Major`, `Moderate`, `Minor`, `Unknown`), prioritizing entities with rich surface forms so they can be paired with `E` and `F` via `base_group_id`.
   - Assigns canonical substance surface forms (`entity_type = "Canonical"`).
2. **Node `C` — Chained Interaction Sampling (`chained_interaction`):**
   - Samples $N = 3$ and $N = 4$ connected subgraphs from `pos_builder`:
     - **Open Chains** $(A - B - C)$: $(A, B) \in E_{\text{ddi}}$ and $(B, C) \in E_{\text{ddi}}$, while $(A, C)$ satisfies the Family-Safe DDI Subtraction Rule (`is_negative_pair(A, C) == True`).
     - **Triangles / Cliques** $(A - B - C - A)$: All $\binom{3}{2} = 3$ pairs interact in $E_{\text{ddi}}$.
   - Assigns canonical substance surface forms (`entity_type = "Canonical"`).
3. **Node `D` — Negative Sampling (`negative_sampling`):**
   - Samples $N = 2$ (2-hop hard negatives) and $N = 3$ (safe regimens) from `neg_builder` where all $\binom{N}{2}$ pairs are family-safe non-interacting pairs (`expected_has_interaction = False`), stratified across `Canonical`, `Mixed`, and `Full Brand/Alias` surface forms.
4. **Node `E` — Mixed Complexity Sampling (`mixed_complexity`):**
   - Takes base drug sets from `B` and `C` (preserving `base_group_id`) and assigns heterogeneous surface forms within the same query: `1 Brand/Product` + `1 PreciseIngredient/Synonym` + `1 Canonical` for $N = 3$, and `1 Brand/Product` + `1 PIN/Synonym/Canonical` for $N = 2$.
5. **Node `F` — High-Level Sampling (`high_level_full_brand_alias`):**
   - Takes base drug sets from `B` and `C` (preserving `base_group_id`) and replaces **100%** of entities with non-canonical surface forms (`Brand`, `Product`, `PreciseIngredient`, or `Synonym` from the `IN`/`PIN`-indexed reference concepts), ensuring zero canonical substance names appear in the query.

### Stage Exit Invariants
- Counterfactual samples across `B`/`C`, `E`, and `F` share identical `base_group_id` drug sets for controlled comparison.
- In `F`, 100% of entities satisfy `entity.entity_type != "Canonical"` and `entity.surface_form.lower() != entity.canonical_name.lower()`.

---

## Stage 4: Natural Query & Ground-Truth Answer Generation (`Nodes G–H`)

### Objective
Convert sampled entity records into natural-language clinical queries (`Node G`) and deterministic ground-truth interaction specifications and reference answers (`Node H`).

### Target Modules
- `src/evaluation_ddi_rag/generators/query_gen.py` (Node `G`)
- `src/evaluation_ddi_rag/generators/answer_gen.py` (Node `H`)

### Core Engineering Design
1. **Node `G` — Natural Query Generation (`QueryGenerator`):**
   - Renders clinical and patient-facing question templates for $N = 2$ and $N \ge 3$ entities.
   - Strictly embeds each entity's assigned `surface_form` verbatim without pre-normalizing `Brand`, `Product`, `PIN`, or `Synonym` terms.
2. **Node `H` — Answer Generation (`AnswerGenerator`):**
   - Evaluates all $\binom{N}{2}$ pairs among the sample's entities via `pos_builder.get_ddi(u, v)`.
   - Populates `required_interactions` with canonically sorted `pair: ["name_a", "name_b"]` and deduplicated `interactions: [{"category": ..., "severity": ...}]` (preserving `"Unknown"` alongside `"Major"`, `"Moderate"`, and `"Minor"`).
   - Populates `non_interacting_pairs` for all family-safe non-interacting pairs among the $\binom{N}{2}$ combinations.
   - Sets `expected_has_interaction = len(required_interactions) > 0` and constructs a deterministic `reference_answer` explicitly linking each `surface_form (canonical_name)` to the interaction severities and safe pairs.

### Stage Exit Invariants
- Every `entity.surface_form` appears verbatim inside `sample.query`.
- For every sample of size $N$, `len(required_interactions) + len(non_interacting_pairs)` equals $\binom{N}{2}$.

---

## Stage 5: Pipeline Orchestration, Dataset Export & Verification CLI

### Objective
Wire Stages 1–4 into an end-to-end reproducible pipeline with a CLI entry point that exports `hybrid_eval_dataset.json` and runs automated dataset quality checks.

### Target Modules
- `src/evaluation_ddi_rag/pipeline.py`
- `src/evaluation_ddi_rag/cli.py`

### Core Engineering Design
1. **End-to-End Pipeline Orchestrator (`pipeline.py`):**
   - Initializes `KnowledgeBuffer` (`Stage 1`), builds `PositiveDDIFetcher` and `NegativeDDIFetcher` (`Stage 2`), runs samplers `B, C, D, E, F` (`Stage 3`), applies `QueryGenerator` and `AnswerGenerator` (`Stage 4`), and validates all output records.
2. **CLI & Diagnostic Summary (`cli.py`):**
   - Exposes CLI flags (`--output datasets/hybrid_eval_dataset.json`, `--seed 42`, `--samples-per-tier`).
   - Prints a structured diagnostic report covering loader counts (`IN–IN`, `IN–PIN`, `PIN–PIN` pair counts, severity distribution including `"Unknown"`, brand/product coverage for `IN` and `PIN`) and generated dataset distributions per `sampling_type`.

### Stage Exit Invariants
- Running `uv run evaluation-ddi-rag` deterministically generates `hybrid_eval_dataset.json` conforming 100% to the target schema and passing all stage invariants.

