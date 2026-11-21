# Stage 3 Sampling Assumptions & Architectural Validation (`stages-validation.md`)

**Author:** Senior AI Engineer & Senior Python Engineer  
**Scope:** Critical evaluation of the assumptions behind `stage_1` (`one_interaction`), `stage_2` (`chained_interaction`), `stage_3` (`mixed_complexity`), and `stage_4` (`high_level`), comparing the **Current Implementation (Upstream Pre-Filtering)** against **Your Proposed Architecture (Pure `ddi_loader` in Stages 1–2; Surface Eligibility Scoped to Stages 3–4)**.

---

## 1. Executive Summary & Direct Answer ("WDYT?")

**Your intuition is architecturally and scientifically spot-on.**

In the current codebase ([`src/evaluation_ddi_rag/stages/`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages)), `require_counterfactual_surface=True` was placed inside **`stage_1` (`OneInteractionSampler`)** and **`stage_2` (`ChainedInteractionSampler`)** under the assumption that `stage_3` (`mixed_complexity`) and `stage_4` (`high_level`) are strictly **1-to-1 surface rewriters** of the exact same `SampledGroup` list emitted by Stages 1 and 2.

However, placing `require_counterfactual_surface` inside Stages 1 and 2 creates **three real problems** that your mental model fixes:

1. **Architectural Layer Violation:** `stage_1` and `stage_2` only emit `"Canonical"` drug names (which come 100% from `ddi_loader` + `rxcui_to_substance_concept`), yet they are forced to depend on `SurfaceAssigner` (`REF`: `brand_ref_concept`, `product_ref_concept`, `synonym_ref_concept`).
2. **Dataset Coverage Bias in Canonical Stages:** Pre-filtering `stage_1` and `stage_2` with Stage 4's strictest lexical rule (`can_support_high_level`) silently excludes **`91` DDI-participating substances** (`85 IN` + `6 PIN`) and **`9,465` valid `ddi_loader` pairs (`7.09%`)**—including **`20.7%` of all `IN–PIN` pairs** (`854 / 4,121`) and **`29.2%` of all `PIN–PIN` pairs** (`7 / 24`)—from ever being evaluated in canonical pairwise or chained queries.
3. **Over-Constraining `stage_3` (`mixed_complexity`) with `stage_4` (`high_level`) Rules:** `stage_3` allows `1 Canonical` entity plus non-canonical forms (including single-ingredient `Product` strings like `"saquinavir 200 MG Oral Capsule"` that contain the canonical name). Filtering upstream by Stage 4's strict lexical non-overlap rule needlessly blocks **`9,390` additional valid pairs** that `stage_3` could easily support (`133,380 / 133,455` pairs = **`99.94%`** of `ddi_loader` have at least one drug with a Phase-1 non-canonical surface form).

---

## 2. Side-by-Side Comparison: My Current Code Assumptions vs. Your Assumption

| Dimension | Current Code Assumption (Upstream Coupled Mirroring) | Your Assumption (Pure `ddi_loader` in Stages 1–2; Surface Rules in Stages 3–4) |
| :--- | :--- | :--- |
| **`stage_1` (`one_interaction`)** | Samples $N=2$ canonical pairs from `ddi_fetcher`, **pre-filtered** by `surface_assigner.can_support_high_level(a) and can_support_high_level(b)` when `require_counterfactual_surface=True`. | Samples $N=2$ canonical pairs **directly from `ddi_fetcher` (`ddi_loader`)** across all `133,455` pairs (`1,606` substances). Zero `REF` / `require_counterfactual_surface` filtering. |
| **`stage_2` (`chained_interaction`)** | Samples $N=3$ (open chains, triangles) and $N=4$ canonical groups from `ddi_fetcher`, **pre-filtered** by `surface_assigner.can_support_high_level(rxcui)`. | Samples $N=3/4$ canonical chains **directly from `ddi_fetcher`** (`ddi_loader` positive edges + `is_non_interacting_pair` negative edges). Zero `REF` / `require_counterfactual_surface` filtering. |
| **`stage_3` (`mixed_complexity`)** | Pure transformer over `base_groups` from Stages 1–2; assumes every entity in every incoming group already has non-canonical `REF` forms because Stages 1–2 pre-filtered them. | Uses `REF` (`brand_ref_concept`, `product_ref_concept`, `synonym_ref_concept`) and checks **mixed surface eligibility** (`can_support_mixed_non_canonical`) at Stage 3. |
| **`stage_4` (`high_level`)** | Pure transformer over `base_groups` from Stages 1–2; assumes every entity in every incoming group already satisfies `can_support_high_level()`. | Uses `REF` and enforces **`require_counterfactual_surface` / strict lexical distinctness** (`canonical_name.lower() not in surface_form.lower()`) at Stage 4. |

---

## 3. Stage-by-Stage Assumption Breakdown & Live Empirical Audit

We audited the live `KnowledgeBuffer` (`18,377` substances, `133,455` resolved DDI pairs across `1,606` participants) to quantify the exact impact on every stage:

| Pool / Eligibility Tier | Eligible Participants (`/ 1,606`) | Eligible `IN–IN` Pairs (`/ 129,310`) | Eligible `IN–PIN` Pairs (`/ 4,121`) | Eligible `PIN–PIN` Pairs (`/ 24`) | Total Eligible Pairs (`/ 133,455`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Raw `ddi_loader` (Canonical Stages 1 & 2)** | **`1,606` (`100.0%`)** | **`129,310` (`100.0%`)** | **`4,121` (`100.0%`)** | **`24` (`100.0%`)** | **`133,455` (`100.0%`)** |
| **Stage 3 Mixed Eligible ($\ge 1$ drug has non-canonical `REF`)** | `1,540` (`95.9%`) | `129,250` (`99.95%`) | `4,106` (`99.64%`) | `24` (`100.0%`) | **`133,380` (`99.94%`)** |
| **Stage 3 All-Entities Non-Canonical (both drugs have `REF`)** | `1,540` (`95.9%`) | `124,481` (`96.27%`) | `3,392` (`82.31%`) | `19` (`79.17%`) | **`127,892` (`95.83%`)** |
| **Stage 4 High-Level Counterfactual (`can_support_high_level` on both)** | `1,515` (`94.3%`) | `120,706` (`93.35%`) | `3,267` (`79.28%`) | `17` (`70.83%`) | **`123,990` (`92.91%`)** |

### 3.1 `stage_1`: `OneInteractionSampler` (`one_interaction.py`)
- **Purpose in RAG Evaluation:** Establish the upper-bound pairwise ($N=2$) retrieval baseline (`MRR`, `Recall@K`, `Precision@K`) across `K0`, `K1`, and `K2` when query entities match canonical substance names directly (`surface_form == canonical_name`).
- **What `stage_1` actually needs:**
  - `ddi_fetcher.iter_ddi_pairs()`, `ddi_fetcher.get_ddi(a, b)` (for severity stratification: `Major`, `Moderate`, `Minor`, `Unknown`), and `ddi_fetcher.get_pair_type(a, b)` (for `IN–IN`, `IN–PIN`, `PIN–PIN` stratification).
  - Canonical name lookup from `rxcui_to_substance_concept[rxcui].name`.
- **Verdict on Assumption:**
  - `stage_1` should draw directly from `ddi_loader` via `DDIFetcher` without `require_counterfactual_surface` filtering out the `91` canonical-only substances (such as `saquinavir`, `fosnetupitant`, `enfortumab vedotin`, `indacaterol`, `regadenoson`, `choline salicylate`, and `bismuth subcitrate potassium`).

### 3.2 `stage_2`: `ChainedInteractionSampler` (`chained_interaction.py`)
- **Purpose in RAG Evaluation:** Evaluate multi-hop / multi-fact retrieval over $N=3$ open chains ($A - B - C$ where $(A, B)$ and $(B, C)$ interact and $(A, C)$ is verified non-interacting via `is_non_interacting_pair`), $N=3$ closed triangles (all 3 pairs interact), and optional $N=4$ chains—using **100% Canonical** surface forms so topological difficulty is isolated from lexical alias resolution.
- **What `stage_2` actually needs:**
  - `ddi_fetcher.ddi_participants`, `ddi_fetcher.get_interacting_partners(b)`, `ddi_fetcher.get_ddi(x, y)`, `ddi_fetcher.is_non_interacting_pair(x, y)`, and `ddi_fetcher.root_in(x)`.
  - Canonical name lookup from `rxcui_to_substance_concept[rxcui].name`.
- **Verdict on Assumption:**
  - Like `stage_1`, `stage_2` tests topological complexity under canonical names and should operate purely over `DDIFetcher` (`ddi_loader` + `substance_loader`) without requiring every node in the chain to possess a lexically distinct commercial brand/synonym.

### 3.3 `stage_3`: `MixedComplexitySampler` (`mixed_complexity.py`)
- **Purpose in RAG Evaluation:** Simulate realistic clinical queries where a clinician or patient mixes **1 Canonical ingredient name** with **non-canonical surface forms** (`Brand`, `Product`, `Synonym`, e.g., *"Can a patient taking Warfarin (Canonical) be prescribed Prilosec (Brand)?"*).
- **What `stage_3` actually needs:**
  - For an $N$-drug group, `1` entity is assigned `"Canonical"` and the remaining $N-1$ entities are assigned non-canonical Phase-1 forms (`Brand`, `Product`, `Synonym`).
  - Crucially, for $N=2$ pairs, **only 1 of the 2 drugs needs a non-canonical surface form** if the other drug is assigned the `"Canonical"` slot! Across `ddi_loader`, **`133,380 / 133,455` (`99.94%`)** of all pairs satisfy this.
  - Furthermore, single-ingredient `Product` strings that contain the ingredient name (e.g., `"omeprazole 20 MG Delayed Release Oral Capsule"`) are valid in `stage_3`, because `stage_3` tests noisy prescription-product strings alongside brands and synonyms rather than 100% lexical hiding.

### 3.4 `stage_4`: `HighLevelSampler` (`high_level.py`)
- **Purpose in RAG Evaluation:** Execute the **strict lexical-collapse stress test** (`K0` vs. `K1`/`K2`). Every single entity ($100\%$) in the query is replaced by a non-canonical surface form (`Brand`, `Synonym`, or `Product`) that **does not contain the canonical ingredient name as a substring**:
  $$\texttt{canonical\_name.lower()} \notin \texttt{surface\_form.lower()}$$
- **Where `require_counterfactual_surface` truly belongs:**
  - This constraint (`can_support_high_level`) is specifically the **Stage 4 High-Level Counterfactual Surface requirement**.
  - In `stage_4`, if a drug's surface form leaked its canonical name (which happens in `99.4%` of RxNorm `Product` names), a naive `K0` BM25 retriever would match the canonical DDInter document via token overlap, defeating the purpose of Stage 4.

---

## 4. Architectural Options for Aligning the Code with Your Assumption

Depending on whether you want **Stages 3 & 4 to transform the groups from Stages 1 & 2** or **sample their own groups from `DDIFetcher`**, there are two clean engineering designs:

```mermaid
flowchart TB
    subgraph OptionA["Option A: Pure Stages 1–2 + Stage-Scoped Eligibility in Stages 3–4 (Mirrored base_group_id)"]
        direction LR
        F_A["DDIFetcher<br/>(ddi_loader + substance_loader)"] --> S1_A["Stage 1: OneInteractionSampler<br/>(100% pure ddi_loader)"]
        F_A --> S2_A["Stage 2: ChainedInteractionSampler<br/>(100% pure ddi_loader)"]
        S1_A & S2_A -->|"base_groups"| S3_A["Stage 3: MixedComplexitySampler<br/>(Pins Canonical slot to any drug lacking REF;<br/>checks mixed eligibility here)"]
        S1_A & S2_A -->|"base_groups"| S4_A["Stage 4: HighLevelSampler<br/>(Enforces require_counterfactual_surface<br/>/ can_support_high_level here)"]
    end

    subgraph OptionB["Option B: Independent Sampling per Stage (Each Stage Queries DDIFetcher)"]
        direction LR
        F_B["DDIFetcher<br/>(ddi_loader + substance_loader)"] --> S1_B["Stage 1: OneInteractionSampler<br/>(Pure ddi_loader -> Canonical)"]
        F_B --> S2_B["Stage 2: ChainedInteractionSampler<br/>(Pure ddi_loader -> Canonical)"]
        F_B --> S3_B["Stage 3: MixedComplexitySampler<br/>(DDIFetcher + SurfaceAssigner:<br/>can_support_mixed_non_canonical)"]
        F_B --> S4_B["Stage 4: HighLevelSampler<br/>(DDIFetcher + SurfaceAssigner:<br/>require_counterfactual_surface)"]
    end
```

### Option A: Pure `ddi_loader` in Stages 1–2 + Counterfactual Mirroring Guarded Inside Stages 3–4
1. **Stages 1 & 2 (`one_interaction`, `chained_interaction`)**:
   - Remove `require_counterfactual_surface` pre-filtering from Stages 1 & 2 (or default it to `False` on Stages 1 & 2). They sample directly from the full `133,455` pairs in `ddi_loader` and assign canonical names.
2. **Stage 3 (`mixed_complexity`)**:
   - Receives `base_groups` from Stages 1 & 2.
   - Smart slot assignment: if a group has one entity without a non-canonical `REF` surface form, Stage 3 deterministically assigns that entity the `"Canonical"` slot and assigns non-canonical forms (`Brand`/`Product`/`Synonym`) to the remaining entities. (Works for `99.94%` of all pairs in `ddi_loader`!)
3. **Stage 4 (`high_level`)**:
   - Owns `require_counterfactual_surface: bool = True`.
   - Enforces `can_support_high_level` across entities in Stage 4 (either filtering/resampling ineligible base groups via `DDIFetcher` so Stage 4 still outputs a full quota of 100% lexically distinct groups, or falling back to non-lexically-distinct non-canonical forms when `require_counterfactual_surface=False`).

### Option B: Fully Independent Samplers (`stage_1`..`stage_4` All Sample from `DDIFetcher`)
1. **`stage_1` & `stage_2`** depend **only** on `DDIFetcher` (zero `SurfaceAssigner` dependency!) and sample canonical pairs/chains directly from `ddi_loader`.
2. **`stage_3` (`MixedComplexitySampler`)** takes `(ddi_fetcher, surface_assigner, config)` and samples pairs/chains where entities satisfy `can_support_mixed_non_canonical`.
3. **`stage_4` (`HighLevelSampler`)** takes `(ddi_fetcher, surface_assigner, config)` and samples pairs/chains where all entities satisfy `can_support_high_level` (`require_counterfactual_surface`).

### Senior AI Engineer Recommendation
- **Your assumption that `stage_1` and `stage_2` should only use pairs directly from `ddi_loader` (via `DDIFetcher`) without `require_counterfactual_surface` pre-filtering is 100% right.** It eliminates the `REF` layer leak into canonical samplers and restores full coverage over all `1,606` DDI substances (especially `IN–PIN` and `PIN–PIN` pairs).
- Moving `require_counterfactual_surface` / `REF` surface eligibility exclusively into **`stage_3` (`mixed_complexity`)** and **`stage_4` (`high_level`)** aligns the implementation 1-to-1 with your architecture dependency diagram (`stage_1 & stage_2 -> DDIFetcher`, `stage_3 & stage_4 -> DDIFetcher + REF`).

---

## 5. Multi-Drug (`N > 2`) Sub-Stage Analysis Across Every Stage

**Requirement:** Add a multi-drug (`N > 2` drugs per query) sub-stage to **every** stage (`stage_1` through `stage_4`), with both the multi-drug cardinality (`N > 2`, e.g., `multi_drug_sizes = (3, 4)`) and per-stage multi-drug sample quotas configured in `SamplingConfig`.

### 5.1 Senior AI Engineer Verdict: Why Adding `N > 2` to Every Stage Strengthens the Benchmark

Adding an explicit `N > 2` sub-stage to **all four stages**—especially **`stage_1` (`one_interaction`)**—directly solves a real clinical polypharmacy evaluation gap:

1. **Why `stage_1` (`one_interaction`) with `N > 2` Drugs Is High-Value (Precision@K & Hard Distractor Resistance):**
   - Real patients rarely take only 2 medications; they take $N \in \{3, 4, 5\}$ drugs where **only one pair interacts** and the other $N - 2$ drugs are safe co-medications (e.g., *"I take Warfarin, Aspirin, and Metformin — are there any interactions?"* where only `(Warfarin, Aspirin)` interacts).
   - **Critical Design Choice — Hard In-Corpus Distractors (`ddi_participants`) vs. Non-Participants:**
     - If distractor drugs $D_1, \dots, D_{N-2}$ are drawn from `ddi_fetcher.ddi_participants` (`1,606` drugs that **actually appear in DDInter 2.0 documents** with *other* drugs) while strictly satisfying `ddi_fetcher.is_non_interacting_pair(X, D_i)` against every drug $X$ already in the group, then:
       - Ground truth remains **100% unambiguous** (`len(interacting_pairs) == 1`, `len(non_interacting_pairs) == N*(N-1)//2 - 1`, zero Exclusion Zone leakage, distinct `root_in` across all $N$ drugs).
       - Dense + BM25 retrievers (`K0`, `K1`, `K2`) are genuinely stress-tested against **hard clinical distractors** (irrelevant DDInter documents mentioning $D_i$), measuring **Precision@K** and **MRR** degradation under polypharmacy noise.
2. **Why `stage_2` (`chained_interaction`) Stays Clean on `N = 3` (No `chained_multi` Needed in Stage 2):**
   - `stage_2` is already inherently `N = 3` (`open_chain` and `triangle`), establishing a focused canonical 3-drug multi-hop baseline without unnecessary `N >= 4` complexity. Multi-drug expansion sub-stages (`one_interaction_multi` / `chained_multi`) belong specifically in **`stage_1`, `stage_3`, and `stage_4`**.
3. **Why `stage_3` (`mixed_complexity`) and `stage_4` (`high_level`) Need Both `N = 2` and `N > 2`:**
   - Having both **Sub-Stage A (`N = 2`)** and **Sub-Stage B (`N > 2`: single-interaction with distractors + chained open/triangle/`chained_multi`)** inside `stage_3` and `stage_4` lets downstream evaluation isolate **polypharmacy noise + lexical indirection** across all combinations:
     - Canonical + 2 drugs (`stage_1` 1A) vs. Canonical + `> 2` drugs (`stage_1` 1B, `stage_2` $N=3$)
     - Mixed surface + 2 drugs (`stage_3` 3A) vs. Mixed surface + `> 2` drugs (`stage_3` 3B)
     - High-Level lexically distinct + 2 drugs (`stage_4` 4A) vs. High-Level + `> 2` drugs (`stage_4` 4B)

### 5.2 Empirical Feasibility Audit for `N = 3, 4, 5` Multi-Drug Sampling (Live Dataset)

We benchmarked both **Hard-Distractor Single-Interaction (`one_interaction_multi`)** and **Connected Multi-Drug Chain (`chained_multi`)** sampling on the live `DDIFetcher` (`1,606` participants) and High-Level pool (`1,515` participants):

| Topology Primitive | Target Pool | Drug Count `N` | Yield (`50` target) | Checks / Attempts | Runtime |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `one_interaction_multi` (1 DDI + `N-2` hard distractors) | Full `ddi_loader` (`1,606`) | `N = 3` | `50 / 50` (`100%`) | `79` checks | `0.8 ms` |
| `one_interaction_multi` (1 DDI + `N-2` hard distractors) | Full `ddi_loader` (`1,606`) | `N = 4` | `50 / 50` (`100%`) | `150` checks | `1.3 ms` |
| `one_interaction_multi` (1 DDI + `N-2` hard distractors) | Full `ddi_loader` (`1,606`) | `N = 5` | `50 / 50` (`100%`) | `247` checks | `2.1 ms` |
| `one_interaction_multi` (1 DDI + `N-2` hard distractors) | High-Level (`1,515`) | `N = 3` | `50 / 50` (`100%`) | `79` checks | `0.6 ms` |
| `one_interaction_multi` (1 DDI + `N-2` hard distractors) | High-Level (`1,515`) | `N = 4` | `50 / 50` (`100%`) | `151` checks | `1.0 ms` |
| `one_interaction_multi` (1 DDI + `N-2` hard distractors) | High-Level (`1,515`) | `N = 5` | `50 / 50` (`100%`) | `237` checks | `1.5 ms` |
| `chained_multi` (connected, $\ge N-1$ DDIs, full partition) | Full `ddi_loader` (`1,606`) | `N = 4` | `50 / 50` (`100%`) | `50` attempts | `8.9 ms` |
| `chained_multi` (connected, $\ge N-1$ DDIs, full partition) | Full `ddi_loader` (`1,606`) | `N = 5` | `50 / 50` (`100%`) | `50` attempts | `11.6 ms` |
| `chained_multi` (connected, $\ge N-1$ DDIs, full partition) | High-Level (`1,515`) | `N = 4` | `50 / 50` (`100%`) | `52` attempts | `6.6 ms` |
| `chained_multi` (connected, $\ge N-1$ DDIs, full partition) | High-Level (`1,515`) | `N = 5` | `50 / 50` (`100%`) | `50` attempts | `11.2 ms` |

**Conclusion:** Sampling `N = 3, 4, 5` hard-distractor and connected-chain groups achieves **100% yield in ~1–12 ms** with zero Exclusion Zone leakage.

### 5.3 Unified Sub-Stage Structure & `SamplingConfig` Plan (Option B + `N > 2`)

| Stage | Sub-Stage A (`N = 2`) | Sub-Stage B (`N > 2`, using `multi_drug_sizes`) | `SamplingConfig` Fields |
| :--- | :--- | :--- | :--- |
| **`stage_1`: `OneInteractionSampler`** (Pure `DDIFetcher`, Canonical) | `pair` ($N = 2$, 1 DDI) | `one_interaction_multi` ($N \in \text{multi\_drug\_sizes}$, 1 DDI + $N-2$ hard distractors) | `n_one_interaction`, `n_one_interaction_multi`, `multi_drug_sizes` |
| **`stage_2`: `ChainedInteractionSampler`** (Pure `DDIFetcher`, Canonical) | *(N/A — chains require $N = 3$)* | `open_chain` & `triangle` ($N = 3$ only — **no `chained_multi`**; `chained_multi` scoped to `stage_3` & `stage_4`) | `n_chained_open`, `n_chained_triangle` |
| **`stage_3`: `MixedComplexitySampler`** (`DDIFetcher` + `SurfaceAssigner`, Mixed) | `pair` ($N = 2$, 1 Canonical + 1 REF) | `one_interaction_multi` ($N > 2$) + `open_chain`/`triangle` ($N = 3$) + `chained_multi` ($N \ge 4$) — 1 Canonical + $N-1$ REF | `n_mixed_pairs`, `n_mixed_one_interaction_multi`, `n_mixed_open`, `n_mixed_triangle`, `n_mixed_chained_multi`, `multi_drug_sizes` |
| **`stage_4`: `HighLevelSampler`** (`DDIFetcher` + `SurfaceAssigner`, High-Level) | `pair` ($N = 2$, 100% High-Level) | `one_interaction_multi` ($N > 2$) + `open_chain`/`triangle` ($N = 3$) + `chained_multi` ($N \ge 4$) — 100% High-Level (`require_counterfactual_surface`) | `n_high_level_pairs`, `n_high_level_one_interaction_multi`, `n_high_level_open`, `n_high_level_triangle`, `n_high_level_chained_multi`, `multi_drug_sizes`, `require_counterfactual_surface` |

> **Full Implementation Specification:** See [`stages-refactor.md`](file:///home/dhanar/Projects/evaluation-ddi-rag/stages-refactor.md) and GitHub [Issue #13](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/13) for the exact dataclass definitions, `__post_init__` validation rules, `_topology.py` primitives, and test migration checklist.
