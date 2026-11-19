# Hybrid RAG Evaluation & Dataset Generation Plan (`K0`, `K1`, `K2`)

## 1. Executive Summary & Synthesis of Architecture

This plan unifies your updated **Stage Loader & Concept Reference Design (`dataset_loader.md`)** with your **Hybrid RAG Evaluation Guide (`K0`, `K1`, `K2`)** into a scientifically rigorous dataset generation architecture designed for downstream retrieval evaluation using **MRR**, **Recall@K**, and **Precision@K**.

### Core Research Hypothesis
> *"Does a higher Knowledge Level (`K0` Granular → `K1` Moderately Enriched → `K2` Self-Contained) lead to better Hybrid Retrieval (Dense + BM25) and QA performance when queries exhibit increasing lexical indirection (Canonical IN/PIN → Synonym/Salt Form → Brand/Product) and topological complexity (Single Pair → Multi-Drug Polypharmacy)?"*

### Why This Unified Design Works Best (Senior AI & Python Engineer Analysis)
1. **First-Class Support for `IN–IN`, `IN–PIN`, and `PIN–PIN` DDI Records:**
   - DDInter 2.0 records drug interactions not only between base active ingredients (`IN ↔ IN`), but also between an ingredient and a precise ingredient (`IN ↔ PIN`, e.g., `acarbose` ↔ `medroxyprogesterone acetate`) and between two precise ingredients (`PIN ↔ PIN`, e.g., `chenodeoxycholic acid` ↔ `fenofibric acid`).
   - Instead of prematurely collapsing `PIN` RxCUIs to `IN` RxCUIs during DDI loading (which would merge distinct clinical biologics/salts such as `ado-trastuzumab emtansine` and `trastuzumab deruxtecan` into `trastuzumab`), `ddi_loader`, `substance_loader`, `brand_ref_concept`, and `product_ref_concept` natively index **both `INGREDIENT` (`IN`) and `PRECISE_INGREDIENT` (`PIN`) RxCUIs**.
2. **Orthogonal Separation of Topology vs. Lexical Difficulty (`B–D` vs. `E–F`):**
   - **Topological Complexity** is controlled by the number of drugs $N$ and the interaction subgraph structure:
     - `B` (**One Interaction**): $N = 2$ drugs, $1$ interacting pair (`IN–IN`, `IN–PIN`, or `PIN–PIN`).
     - `C` (**Chained Interaction**): $N \ge 3$ drugs — e.g., a 3-drug open chain $A - B - C$ where $(A, B)$ and $(B, C)$ interact while $(A, C)$ has no recorded interaction, or a full 3-drug triangle where all $\binom{3}{2} = 3$ pairs interact.
     - `D` (**Negative Sampling**): $N = 2$ or $N = 3$ high-degree in-vocabulary substances (`IN` or `PIN`) with $0$ interacting pairs.
   - **Lexical Surface Difficulty** is controlled by how the entities in those topologies are expressed in the query:
     - **Baseline Canonical (`B`, `C`, `D`):** Entities use their canonical DDInter/RxNorm substance surface form (`IN` or `PIN`).
     - **Mixed Complexity (`E`):** Entities within the *same* query combine heterogeneous surface forms (`1 Brand/Product` + `1 PIN/Synonym` + `1 Canonical`).
     - **High-Level Full Brand/Alias (`F`):** **100%** of entities in the query are replaced with non-canonical `Brand`, `Product`, or `Synonym/PIN` surface forms (zero canonical names appear in the query text).
   - **Counterfactual Pairing Advantage:** By generating `Canonical`, `Mixed Complexity (E)`, and `Full Brand/Alias (F)` variants from the **same underlying drug sets** (linked via `base_group_id`), downstream retrieval evaluation can directly compare **MRR**, **Recall@K**, and **Precision@K** across `K0`, `K1`, and `K2` with zero confounding variance.

---

## 2. Empirical Data Audit (Findings from `datasets/`)

We executed a preliminary audit against the actual CSV files in `datasets/rxnorm/` and `datasets/ddinter2.0/` using the updated `IN` + `PIN` loader design in `dataset_loader.md`:

### 2.1 Dual `IN` & `PIN` Resolution in DDInter 2.0 (`IN–IN`, `IN–PIN`, `PIN–PIN`)
Auditing all 8 files in `datasets/ddinter2.0/` (`ddinter_downloads_code_{A,B,D,H,L,P,R,V}.csv`) when resolving substances to their exact origin RxCUI (`IN` or `PIN`):
- **Total Raw Rows:** `222,383`
- **Resolved Rows (via `rxcui_substance_resolver` + `synonym_ref_loader`):** `184,246` (`82.85%`), spanning **`1,606` distinct DDInter substance nodes** (`1,554` `IN` RxCUIs and `52` `PIN` RxCUIs).
- **Unique Resolved Substance Pairs (`133,455` total pairs):**
  - **`IN ↔ IN` pairs:** `129,310` (`96.89%`)
  - **`IN ↔ PIN` pairs:** `4,121` (`3.09%`, e.g., `acarbose` [`IN: 16681`] ↔ `megestrol acetate` [`PIN: 29451`], or pairings involving `valproic acid` [`PIN: 11118`], `mefenamic acid` [`PIN: 6693`], `isosorbide mononitrate` [`PIN: 28004`])
  - **`PIN ↔ PIN` pairs:** `24` (`0.02%`, e.g., `chenodeoxycholic acid` [`PIN: 2323`] ↔ `fenofibric acid` [`PIN: 24852`])
- **Why Preserving `PIN` RxCUIs in `ddi_loader` Matters:**
  - Out of the `52` `PIN` nodes in DDInter 2.0, `7` have a parent `IN` that *also* appears independently in DDInter 2.0 (for example, the distinct oncology antibody-drug conjugates `ado-trastuzumab emtansine` [`PIN: 1371041`] and `trastuzumab deruxtecan` [`PIN: 2267582`] vs. base `trastuzumab` [`IN: 224905`], or `fenofibric acid` [`PIN: 24852`] vs. `fenofibrate` [`IN: 8703`]). Keeping `IN` and `PIN` RxCUIs distinct preserves all `220` additional pair interactions (`133,455` vs. `133,235`) and keeps exact DDInter drug identities intact.

### 2.2 Brand & Product Filtering Criteria for `IN` and `PIN` Keys
In `dataset_loader.md`, both `brand_ref_concept` and `product_ref_concept` are keyed by **`String concept (INGREDIENT or PRECISE_INGREDIENT)`**:
- **Homogeneous Single-Substance Brand Criterion (`brand_ref_concept`):**
  A brand entry is selected if **all products mapped under that brand share the exact same single active ingredient (substance), regardless of the number of products, dosage strengths, or formulations**.
  - **For `IN` keys (`ingredients` column):** All products under the brand share the exact same single `IN` (`nunique(in_set) == 1` and `len(in_set) == 1`). This retains **`4,034` unambiguous single-`IN` brands** (such as `Coumadin` with 7 products → `warfarin` [`11289`], `Prilosec` with 6 products → `omeprazole` [`7646`], `Tylenol` with 8 products → `acetaminophen` [`161`], `Advil` with 6 products → `ibuprofen` [`5640`]).
  - **For `PIN` keys (`precise_ingredients` column):** All products under the brand must be single-ingredient products overall (`len(in_set) == 1`) AND share the exact same single `PIN` (`nunique(pin_set) == 1` and `len(pin_set) == 1`). Requiring `len(in_set) == 1` prevents 2-drug combination brands that contain one `PIN` and one `IN` (such as `Edarbyclor` = `azilsartan medoxomil` [`PIN`] + `chlorthalidone` [`IN`]) from leaking in, while retaining **`1,204` unambiguous single-`PIN` brands** (such as `Edarbi` → `azilsartan medoxomil` [`PIN: 1091642`], `KADCYLA` → `ado-trastuzumab emtansine` [`PIN: 1371041`], `Qvar` → `beclomethasone dipropionate` [`PIN: 1348`]).
- **Single-Substance Product Criterion (`product_ref_concept`):**
  For every single-ingredient product row (`len(in_set) == 1`), the product name is indexed under its `in_rxcui` key, and if `len(pin_set) == 1`, it is also indexed under its `pin_rxcui` key.

### 2.3 `"Unknown"` Severity Retention Rule
- **An `"Unknown"` severity level in DDInter 2.0 does NOT mean that the interaction is safe or does not exist.**
- Every recorded interaction with `Level == "Unknown"` is retained as a **valid positive interaction** in `ddi_loader` and `pos_builder`, with its severity explicitly preserved as `"Unknown"` in `required_interactions`.
- Recorded `"Unknown"` interactions are **never** excluded or treated as negative interaction cases.

### 2.4 CSV Header & Parsing Normalization Rules
| File | Actual Columns | Parsing / Normalization Requirement |
| :--- | :--- | :--- |
| `rx_norm_ingredients.csv` | `rx_cui,name` | Canonical `IN` table (`14,718` rows). Add `rx_cui` to `substance_loader` and map `name.lower() -> rx_cui` (`IN`) in `rxcui_substance_resolver`. |
| `rx_norm_normalize_precise_ingredients.csv` | `rxcui,rxcui_ingredient,name` | Canonical `PIN` table (`3,659` rows). Add `rxcui` (`PIN`) to `substance_loader`, map `name.lower() -> rxcui` (`PIN`) in `rxcui_substance_resolver`, map `rxcui_ingredient (IN) -> list[name]` in `precise_ref_concept`, and store `pin_to_in[rxcui] = rxcui_ingredient`. |
| `rx_norm_ingredient_synonyms.csv` | `rxcui,name,aliases` | Parse `aliases` via `ast.literal_eval`. Map each `alias['name'].lower() -> rxcui` (origin `IN` RxCUI) in `synonym_ref_loader`. |
| `rx_norm_precise_ingredients_synonyms.csv` | `rxcui,name,aliases` | Parse `aliases` via `ast.literal_eval`. Map each `alias['name'].lower() -> rxcui` (origin `PIN` RxCUI) in `synonym_ref_loader`. |
| `rx_norm_brand_products.csv` | `rx_cui,name,product_rxcui,product_name,ingredients,precise_ingredients` | Parse `ingredients` (`IN`) and `precise_ingredients` (`PIN`) via `ast.literal_eval`; populate `brand_ref_concept` and `product_ref_concept` for both `IN` and `PIN` RxCUI keys. |

---

## 3. Pipeline Architecture & Stage Specifications

```mermaid
flowchart LR
    subgraph REF["Reference Concepts"]
        direction TB
        brand["brand_ref_concept<br/>────────────<br/>RXNORM_BRAND_PRODUCTS<br/>(Key: IN or PIN rxcui)"]
        product["product_ref_concept<br/>────────────<br/>RXNORM_BRAND_PRODUCTS<br/>(Key: IN or PIN rxcui)"]
        precise["precise_ref_concept<br/>────────────<br/>RXNORM_PRECISE_INGREDIENT<br/>(Key: IN rxcui)"]
    end

    pos_builder["Dataset Builder<br/>Positive (pos_builder)"]
    neg_builder["Dataset Builder<br/>Negative (neg_builder)"]

    ddi["ddi_loader<br/>────────────<br/>DDI_INTER_DATASET<br/>IN–IN / IN–PIN / PIN–PIN"]
    substance["substance_loader (ingredient_loader)<br/>────────────<br/>RXNORM_INGREDIENTS (IN)<br/>RXNORM_PRECISE_INGREDIENT (PIN)"]
    resolver["rxcui_substance_resolver<br/>────────────<br/>Concept Name (IN / PIN) -> Origin rxcui"]
    synonym["synonym_ref_loader<br/>────────────<br/>Synonym (IN / PIN) -> Origin rxcui"]

    pos_builder --> brand
    pos_builder --> product
    pos_builder --> precise
    pos_builder -->|Get DDI| ddi

    neg_builder -->|Get Positive DDI| ddi
    neg_builder -->|Get Combination Pairs| substance

    ddi --> resolver
    ddi --> synonym
```

### 3.1 Stage 1: Loader (`src/evaluation_ddi_rag/loaders/`)

All 7 loader structures from `dataset_loader.md` are encapsulated in an in-memory `KnowledgeBuffer`:

```python
@dataclass(frozen=True)
class CategorySeverity:
    source_code: str  # "A" | "B" | "D" | "H" | "L" | "P" | "R" | "V"
    category: str     # Full description, e.g., "Interaction involving alimentary tract and metabolism drugs"
    severity: str     # "Major" | "Moderate" | "Minor" | "Unknown"

@dataclass(frozen=True)
class EvalEntity:
    canonical_name: str   # Canonical IN or PIN name from RxNorm, e.g., "warfarin" or "valproic acid"
    rxcui: str            # Origin IN or PIN rxcui, e.g., "11289" (IN) or "11118" (PIN)
    surface_form: str     # Surface string inserted in query, e.g., "Coumadin"
    entity_type: str      # "Canonical" | "PreciseIngredient" | "Synonym" | "Brand" | "Product"
```

1. **`rxcui_substance_resolver` (`dict[str, str]`):**
   - Source: `RXNORM_INGREDIENTS` and `RXNORM_PRECISE_INGREDIENT`.
   - Maps lowercased concept name (`IN` or `PIN`) → its **origin `rxcui`** (`IN` RxCUI for ingredients, `PIN` RxCUI for precise ingredients; `IN` takes precedence if an exact name appears in both).
   - Also maintains `rxcui_to_name: dict[str, str]`, `rxcui_to_tty: dict[str, Literal["IN", "PIN"]]`, and the parent normalization map `pin_to_in_rxcui: dict[str, str]` (`rxcui -> rxcui_ingredient`).
2. **`synonym_ref_loader` (`dict[str, str]`):**
   - Source: `RXNORM_INGREDIENT_SYNONYMS` and `RXNORM_PRECISE_INGREDIENT_SYNONYMS`.
   - Maps lowercased synonym string (`IN` or `PIN`) → its **origin `rxcui`** (`IN` RxCUI for ingredient synonyms, `PIN` RxCUI for precise ingredient synonyms).
   - Also builds reverse map `synonym_ref_concept: dict[str, list[str]]` (`origin_rxcui -> list[alias]`) for surface-form sampling.
3. **`substance_loader` / `ingredient_loader` (`set[str]`):**
   - Source: `RXNORM_INGREDIENTS` (`14,718` `IN` RxCUIs) and `RXNORM_PRECISE_INGREDIENT` (`3,659` `PIN` RxCUIs), totaling `18,377` substance RxCUIs.
   - Used by `neg_builder` to generate candidate pairwise combinations and subtract positive DDIs.
4. **`precise_ref_concept` (`dict[str, list[str]]`):**
   - Source: `RXNORM_PRECISE_INGREDIENT`.
   - Maps `rxcui_ingredient` (`IN` RxCUI) → `list[str]` of `PIN` surface names (and `in_to_pin_rxcuis: dict[str, list[str]]`).
5. **`brand_ref_concept` (`dict[str, list[str]]`):**
   - Source: `RXNORM_BRAND_PRODUCTS`.
   - Keyed by **both `IN` and `PIN` RxCUIs**: maps `rxcui (IN or PIN) -> list[brand_name]` for all homogeneous single-substance brands (`4,034` single-`IN` brands and `1,204` single-`PIN` brands).
6. **`product_ref_concept` (`dict[str, list[str]]`):**
   - Source: `RXNORM_BRAND_PRODUCTS`.
   - Keyed by **both `IN` and `PIN` RxCUIs**: maps `rxcui (IN or PIN) -> list[product_name]` for single-substance products.
7. **`ddi_loader` (`dict[tuple[str, str], list[CategorySeverity]]`):**
   - Source: `DDI_INTER_DATASET` (`ddinter_downloads_code_{A,B,D,H,L,P,R,V}.csv`).
   - For each row, resolves `Drug_A` and `Drug_B` via `rxcui_substance_resolver.get(name)` first, falling back to `synonym_ref_loader.get(name)`.
   - Stores canonically sorted tuple keys `(min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))` across all three pair combinations:
     - **`IN ↔ IN`** (`129,310` pairs)
     - **`IN ↔ PIN`** (`4,121` pairs)
     - **`PIN ↔ PIN`** (`24` pairs)
   - Retains all severities (`"Major"`, `"Moderate"`, `"Minor"`, and `"Unknown"`), deduplicating `(source_code, category, severity)` per pair.

---

### 3.2 Stage 2: DDI Fetcher — How Positive & Negative DDIs Are Generated

Let $G_{\text{ddi}} = (V_{\text{ddi}}, E_{\text{ddi}})$ denote the resolved DDInter interaction graph where $V_{\text{ddi}} \subseteq V_{\text{IN}} \cup V_{\text{PIN}}$ with $\lvert V_{\text{ddi}} \rvert = 1,606$ nodes (`1,554` `IN` and `52` `PIN`) and $\lvert E_{\text{ddi}} \rvert = 133,455$ edges (`IN–IN`, `IN–PIN`, and `PIN–PIN`).

For any substance $u \in V_{\text{IN}} \cup V_{\text{PIN}}$, let its **base ingredient projection** $\pi(u) \in V_{\text{IN}}$ map a `PIN` RxCUI to its parent `rxcui_ingredient` in `rx_norm_normalize_precise_ingredients.csv` and leave an `IN` RxCUI unchanged:

$$
\pi(u) = \text{parent}_{\text{IN}}(u) \quad \text{for } u \in V_{\text{PIN}}, \qquad \pi(u) = u \quad \text{for } u \in V_{\text{IN}}
$$

And let the **family of substance RxCUIs** sharing the same base ingredient as $u$ be $\mathcal{F}(u) = \lbrace x \in V_{\text{IN}} \cup V_{\text{PIN}} \mid \pi(x) = \pi(u) \rbrace$ (i.e., the base `IN` together with all of its salt/ester `PIN`s).

#### 1. `pos_builder` (`PositiveDDIFetcher`)
- **Direct + Family-Aware DDI Lookup (`get_ddi(u, v)`):**
  - Given any two sampled substances $u, v \in V_{\text{ddi}}$ (whether `IN–IN`, `IN–PIN`, or `PIN–PIN`):
    1. **Exact Match First:** Check if `(min(u, v), max(u, v))` is in `ddi_loader`. This retrieves exact `IN–IN`, `IN–PIN`, and `PIN–PIN` records (preserving specificity for distinct `PIN`s like `ado-trastuzumab emtansine` vs. `trastuzumab deruxtecan`).
    2. **IN–PIN Cross-Resolution Fallback:** When a query entity is expressed as a `PIN` salt form (e.g., `omeprazole magnesium`, `PIN: 203345`) of an `IN` drug whose DDInter record is stored under its parent `IN` (`omeprazole`, `IN: 7646`), `pos_builder` also resolves $(\pi(u), \pi(v))$ in `ddi_loader` if no distinct `PIN`-specific conflict exists.
- **Surface-Form Lookup across `IN` and `PIN` Nodes:**
  - For an `IN` node $u \in V_{\text{IN}}$: fetches brands from `brand_ref_concept[u]`, products from `product_ref_concept[u]`, precise ingredients from `precise_ref_concept[u]`, and synonyms from `synonym_ref_concept[u]`.
  - For a `PIN` node $u \in V_{\text{PIN}}$: fetches PIN-specific brands directly from `brand_ref_concept[u]` (falling back to `brand_ref_concept[pi(u)]` only if $\pi(u)$ has no conflicting sibling `PIN` in $V_{\text{ddi}}$ as a separate DDI node), products from `product_ref_concept[u]`, and PIN synonyms from `synonym_ref_concept[u]`.

#### 2. `neg_builder` (`NegativeDDIFetcher`)
To generate negative pairs and triplets from `substance_loader` (`IN` $\cup$ `PIN`) by subtracting `ddi_loader`, `neg_builder` enforces **both exact pair subtraction and IN–PIN family subtraction** so that a salt form of an interacting drug can never leak into the negative dataset as a false negative:

1. **Candidate Pool:** In-vocabulary substances $u \in V_{\text{ddi}}$ with $\deg(u) \ge 1$ in $G_{\text{ddi}}$, spanning both `IN` and `PIN` nodes with rich surface forms.
2. **No Same-Substance (`IN`–`PIN`) Self-Pairing:**
   A candidate pair $(u, w)$ is valid only if $\pi(u) \neq \pi(w)$ (preventing an `IN` like `omeprazole` from being paired with its own `PIN` `omeprazole magnesium`).
3. **Family-Safe DDI Subtraction Rule:**
   A pair $(u, w)$ is guaranteed non-interacting (`is_negative_pair(u, w) == True`) if and only if **no combination of their `IN`/`PIN` family members interacts in `ddi_loader`**:

$$
\pi(u) \neq \pi(w) \quad \text{and} \quad \forall x \in \mathcal{F}(u),\; \forall y \in \mathcal{F}(w) : (x, y) \notin E_{\text{ddi}}
$$

   - **Why this rule is essential:** In `ddi_loader`, `("7646" [omeprazole, IN], "11289" [warfarin, IN])` is an interacting pair, whereas `"203345"` (`omeprazole magnesium`, `PIN`) is in `substance_loader`. Subtracting only raw tuple `("203345", "11289")` would falsely classify `(omeprazole magnesium, warfarin)` as a safe negative pair! Checking $\mathcal{F}(u) \times \mathcal{F}(w)$ guarantees 100% genuine negative pairs across `IN–IN`, `IN–PIN`, and `PIN–PIN`.
4. **Hard Negative 2-Hop Pairs & Safe Triplets** $(N = 3)$:
   - **2-Hop Hard Negatives** $(N = 2)$: Pairs $(u, w)$ sharing a common interacting partner $v \in V_{\text{ddi}}$ where $(u, v) \in E_{\text{ddi}}$ and $(v, w) \in E_{\text{ddi}}$ that satisfy the Family-Safe DDI Subtraction Rule above.
   - **Safe Multi-Drug Regimens** $(N = 3)$: Triplets $(u, v, w)$ where all $\binom{3}{2} = 3$ pairs satisfy the Family-Safe DDI Subtraction Rule across all $133,455$ edges in $E_{\text{ddi}}$ (including `"Unknown"`).

---

### 3.3 Stage 3: Sampling Construction (`B` → `H`)

| Stage Node | `sampling_type` Value | Topology: Drug Count $N$ | Surface Form Assignment Rule | Primary Research Role in `K0` vs. `K1` vs. `K2` |
| :--- | :--- | :--- | :--- | :--- |
| **`B`: One Interaction** | `one_interaction` | $N = 2$ with $1$ interacting pair in $E_{\text{ddi}}$ (`IN–IN`, `IN–PIN`, or `PIN–PIN`) | Both entities use their canonical substance surface form (`IN` or `PIN`). | Upper-bound baseline retrieval when query terms match `K0` substance names directly. |
| **`C`: Chained Interaction** | `chained_interaction` | $N = 3$ or $N = 4$ decomposed into $\binom{N}{2}$ pairs: e.g., **Open Chain** with $2$ interacting pairs in $E_{\text{ddi}}$ and $1$ family-safe non-interacting pair, or **Triangle** with $3$ interacting pairs in $E_{\text{ddi}}$. | All entities use their canonical substance surface form (`IN` or `PIN`). | Tests multi-fact recall over multiple required pairs without lexical indirection. |
| **`D`: Negative Sampling** | `negative_sampling` | $N = 2$ and $N = 3$ with $0$ interacting pairs across $\mathcal{F}(u) \times \mathcal{F}(w)$ (`expected_has_interaction = false`) | Stratified across `Canonical`, `Mixed`, and `Full Brand/Alias`. | Evaluates false-positive resistance when high-degree `IN`/`PIN` substances with no recorded interaction are co-administered. |
| **`E`: Mixed Complexity** | `mixed_complexity` | Mirrors $N = 2$ and $N = 3$ topologies from `B` and `C`. | **Controlled Mix:** for $N = 3$, `1 Brand` + `1 PreciseIngredient/Synonym` + `1 Canonical`; for $N = 2$, `1 Brand` + `1 PIN/Synonym` (or `Canonical`). | Tests partial lexical gap resolution when one drug anchors in `K0` while others require `K1`/`K2` enrichment. |
| **`F`: High-Level Sampling** | `high_level_full_brand_alias` | Mirrors $N = 2$ and $N = 3$ topologies from `B` and `C`. | **100% Non-Canonical:** Every entity uses a `Brand` (from `brand_ref_concept[rxcui]`) or `Synonym`/`PreciseIngredient`/`Product` alias. Zero canonical names in query. | Direct stress-test of `K1`/`K2` contextual enrichment vs. `K0` lexical collapse. |

#### Node `G`: Natural Query Generation (`QueryGenerator`)
- Uses deterministic, seed-controlled clinical question templates (with optional LLM paraphrasing pass) that **strictly preserve each entity's assigned `surface_form`** without pre-normalizing terms.
- Examples of template diversity:
  - *"Can I take {e1}, {e2}, and {e3} together?"*
  - *"Is it safe to co-administer {e1} with {e2}?"*
  - *"A patient is currently taking {e1} and {e2}. Are there any drug-drug interactions if {e3} is added?"*
  - *"What are the potential interaction risks between {e1}, {e2}, and {e3}?"*

#### Node `H`: Answer Generation (`AnswerGenerator`)
- Deterministically evaluates all $\binom{N}{2}$ entity pairs using `pos_builder.get_ddi(u, v)`:
  - `required_interactions`: Sorted list of interacting pairs `["substance_a", "substance_b"]` (alphabetically sorted by `canonical_name`) present in $E_{\text{ddi}}$, with their deduplicated list of `{"category": ..., "severity": ...}` facts (explicitly preserving `"Unknown"` alongside `"Major"`, `"Moderate"`, and `"Minor"`).
  - `non_interacting_pairs`: Sorted list of non-interacting pairs `["substance_x", "substance_y"]` that satisfy the Family-Safe DDI Subtraction Rule.
  - `expected_has_interaction`: `bool(len(required_interactions) > 0)`.
  - `reference_answer`: Deterministic natural-language summary mapping each `surface_form (canonical_name)` to the exact severities/categories of `required_interactions` and explicitly noting `non_interacting_pairs`.

---

## 4. Final Evaluation Dataset Schema (`hybrid_eval_dataset.json`)

We adopt your exact schema from the guide, supporting `IN–IN`, `IN–PIN`, and `PIN–PIN` interactions as well as `base_group_id` for counterfactual comparisons:

```json
[
  {
    "query_id": "hybrid_eval_mixed_001",
    "base_group_id": "triplet_001",
    "sampling_type": "mixed_complexity",
    "query": "Can I take Coumadin, omeprazole magnesium, and acetaminophen together?",
    "entities": [
      {
        "canonical_name": "warfarin",
        "rxcui": "11289",
        "surface_form": "Coumadin",
        "entity_type": "Brand"
      },
      {
        "canonical_name": "omeprazole",
        "rxcui": "7646",
        "surface_form": "omeprazole magnesium",
        "entity_type": "PreciseIngredient"
      },
      {
        "canonical_name": "acetaminophen",
        "rxcui": "161",
        "surface_form": "acetaminophen",
        "entity_type": "Canonical"
      }
    ],
    "required_interactions": [
      {
        "pair": ["acetaminophen", "omeprazole"],
        "interactions": [
          {
            "category": "Interaction involving alimentary tract and metabolism drugs",
            "severity": "Unknown"
          }
        ]
      },
      {
        "pair": ["acetaminophen", "warfarin"],
        "interactions": [
          {
            "category": "Interaction involving blood and blood forming organs drugs",
            "severity": "Moderate"
          }
        ]
      },
      {
        "pair": ["omeprazole", "warfarin"],
        "interactions": [
          {
            "category": "Interaction involving alimentary tract and metabolism drugs",
            "severity": "Moderate"
          },
          {
            "category": "Interaction involving blood and blood forming organs drugs",
            "severity": "Moderate"
          }
        ]
      }
    ],
    "non_interacting_pairs": [],
    "expected_has_interaction": true,
    "reference_answer": "Combining Coumadin (warfarin), omeprazole magnesium (omeprazole), and acetaminophen carries Moderate interaction risks between acetaminophen-warfarin and omeprazole-warfarin, as well as a recorded interaction of Unknown severity between acetaminophen and omeprazole."
  }
]
```

> [!IMPORTANT]
> **Support for `IN–PIN` / `PIN–PIN` Pairs & `"Unknown"` Severity:**
> 1. When a DDInter interaction involves a `PIN` node directly (one of the `4,121` `IN–PIN` or `24` `PIN–PIN` pairs, such as `acarbose` [`IN: 16681`] ↔ `medroxyprogesterone acetate` [`PIN: 1000112`]), the entity record stores the exact origin `PIN` `rxcui` (`"1000112"`) and `canonical_name` (`"medroxyprogesterone acetate"`), while `brand_ref_concept["1000112"]` and `product_ref_concept["1000112"]` provide its PIN-level brands and products.
> 2. Any pair recorded in DDInter with `Level == "Unknown"` is retained as a valid entry inside `required_interactions` with `"severity": "Unknown"`. Only pairs with zero records across all DDInter files and across their `IN`/`PIN` family product $\mathcal{F}(u) \times \mathcal{F}(w)$ appear in `non_interacting_pairs`.

---

## 5. Retrieval Evaluation Scope (`K0`, `K1`, `K2`)

> [!NOTE]
> The detailed evaluation metrics and evaluation methodology will be discussed and specified separately at a later stage.

For the current milestone, this plan focuses **exclusively on dataset generation** (`hybrid_eval_dataset.json`) to support downstream retrieval performance evaluation across knowledge representations `K0`, `K1`, and `K2` using:
- **MRR (Mean Reciprocal Rank)**
- **Recall@K**
- **Precision@K**

By explicitly storing origin `IN`/`PIN` entity mappings (`rxcui`, `canonical_name`, `surface_form`, `entity_type`), complete pair-level ground-truth facts (`required_interactions` across `IN–IN`, `IN–PIN`, and `PIN–PIN` pairs with `"Major"`, `"Moderate"`, `"Minor"`, and `"Unknown"` severities), verified family-safe non-interacting pairs (`non_interacting_pairs`), and counterfactual group identifiers (`base_group_id`), the generated dataset provides all ground-truth signals required by the upcoming retrieval evaluator.

---

## 6. Project Layout (`src/evaluation_ddi_rag/`)

```text
src/evaluation_ddi_rag/
├── __init__.py
├── config.py                  # Loads .env paths & sampling hyperparameters
├── models.py                  # CategorySeverity, EvalEntity, InteractionFact, RequiredInteraction, EvalSampleRecord
├── pipeline.py                # End-to-end dataset generation orchestrator (Stage 1 -> Stage 2 -> Stage 3)
├── loaders/
│   ├── __init__.py
│   ├── resolver.py            # rxcui_substance_resolver (IN & PIN -> origin rxcui) & synonym_ref_loader
│   ├── concepts.py            # substance_loader (IN + PIN), precise_ref_concept, brand_ref_concept (IN + PIN), product_ref_concept (IN + PIN)
│   ├── ddi.py                 # ddi_loader (IN-IN, IN-PIN, PIN-PIN pairs across A-V CSVs; retains Unknown)
│   └── buffer.py              # KnowledgeBuffer container + diagnostic summary report
├── fetchers/
│   ├── __init__.py
│   ├── positive.py            # pos_builder (IN-IN / IN-PIN / PIN-PIN graph + IN/PIN surface-form index)
│   └── negative.py            # neg_builder (substance_loader pairwise subtraction with IN-PIN family guard)
├── samplers/
│   ├── __init__.py
│   ├── one_interaction.py     # Node B: 1-hop pairwise sampling (IN-IN, IN-PIN, PIN-PIN)
│   ├── chained.py             # Node C: N>=3 multi-entity subgraph sampling
│   ├── negative.py            # Node D: non-interacting pair/triplet sampling
│   ├── mixed.py               # Node E: mixed surface-form assignment (Brand + PIN/Syn + Canonical)
│   └── high_level.py          # Node F: 100% non-canonical Brand/Alias assignment
├── generators/
│   ├── __init__.py
│   ├── query_gen.py           # Node G: Natural clinical query generator
│   └── answer_gen.py          # Node H: Deterministic ground-truth & reference_answer builder
└── cli.py                     # CLI entry point to generate hybrid_eval_dataset.json
```

