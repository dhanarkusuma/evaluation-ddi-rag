# Technical Analysis: `EntitySurfaceProfile` in `DDIFetcher` (`ddi_fetcher.py:101`)

**Target Code:** [`src/evaluation_ddi_rag/fetchers/ddi_fetcher.py`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/fetchers/ddi_fetcher.py#L69-L110) (`surface_profiles[rxcui] = EntitySurfaceProfile(...)`)  
**Author:** Senior Python Engineer  
**Focus:** Memory footprint (CPython reference semantics vs. double storage), why `EntitySurfaceProfile` exists today, architectural alignment with `Architecture Dependencies`, and recommended refactoring options.

---

## 1. Executive Verdict (TL;DR)

| Question | Short Answer | Key Evidence |
| :--- | :--- | :--- |
| **Is `EntitySurfaceProfile` double-storing strings in RAM?** | **No (0% string duplication).** | CPython `tuple(...)` copies 8-byte pointers (`PyObject*`), not `str` objects. **100.0%** of all `20,390` surface string references share identical `id()` addresses with `KnowledgeBuffer`. |
| **Is it a memory waste?** | **Negligible in RAM (~539 KB), unnecessary in architecture.** | `surface_profiles` uses **539.4 KB** (**2.0%** of `DDIFetcher`, **0.52%** of total Buffer+Fetcher RAM) and takes **5.28 ms** to build. |
| **Should `surface_profiles` stay in `DDIFetcher` if Stage 3 uses `REF` (`product_ref`, `brand_ref`, `precise_ref`)?** | **No — this is an architectural smell, not a RAM bottleneck.** | It violates your `Architecture Dependencies` diagram (`fetcher` should only depend on `substance` + `ddi`, while `STAGES` depend on `REF`), creates **two semantically divergent sources of truth**, and duplicates profile-building logic inside `ddi_fetcher.py`. |

---

## 2. Empirical Memory & Performance Audit (Measured on Live Dataset)

Running `sys.getsizeof` deep traversal and `tracemalloc` against the full RxNorm + DDInter 2.0 dataset reveals where memory actually goes:

### 2.1 Overall Footprint (`KnowledgeBuffer` + `DDIFetcher`)

| Component | Deep / Incremental Memory | Share of Total | Build Time |
| :--- | ---: | ---: | ---: |
| **`KnowledgeBuffer` (Stage 1 Total)** | **77.38 MB** | **74.4%** | **3.58 s** |
| ├─ `ddi_loader` (`133,455` pairs) | 43.16 MB | 41.5% | — |
| ├─ `synonym_ref_concept` (`5,140` keys) | 2.51 MB | 2.4% | — |
| ├─ `product_ref_concept` (`3,050` keys) | 1.68 MB | 1.6% | — |
| ├─ `brand_ref_concept` (`3,045` keys) | 0.86 MB | 0.8% | — |
| └─ `precise_ref_concept` (`2,480` keys) | 0.66 MB | 0.6% | — |
| **`DDIFetcher` (Stage 2 Incremental)** | **26.68 MB** | **25.6%** | **~213 ms** *(~850 ms w/ tracemalloc)* |
| ├─ `partner_lookup` (`1,606` partner sets) | 15.33 MB (`15,330.0 KB`) | 14.7% | 84.4 ms |
| ├─ `potential_positive_root_pairs` (`133,235` tuples) | 11.38 MB (`11,382.5 KB`) | 10.9% | 122.5 ms |
| ├─ **`surface_profiles` (`1,606` profiles)** | **0.53 MB (`539.4 KB`)** | **0.5%** | **5.28 ms** |
| └─ `ddi_participants` (`1,606` RxCUIs) | 0.06 MB (`64.2 KB`) | 0.1% | < 1 ms |
| **Combined Total** | **104.06 MB** | **100.0%** | — |

### 2.2 Inside `surface_profiles` (`539.4 KB` Breakdown)

| Internal Structure | Measured Size | Duplicated vs. Shared? |
| :--- | ---: | :--- |
| `surface_profiles` `dict` hash table (`1,606` entries) | `50.8 KB` | Duplicate index (parallel to `REF` dicts) |
| `EntitySurfaceProfile` slotted instances (`1,606` x `96 B`) | `150.6 KB` | New wrapper objects |
| Inner `tuple` headers (`brands`, `products`, `precise`, `synonyms`) | `338.0 KB` *(unique non-empty)* | Parallel container wrappers (8-byte pointers) |
| Underlying `str` payloads (`20,390` references) | `1,562.3 KB` *(already in Buffer)* | **0 bytes duplicated (100.0% shared `id()`)** |

**Verified CPython String Pointer Sharing (`id(s)` check):**
- `brands`: `4,042 / 4,042` (**100.0%** identical `str` references)
- `products`: `7,713 / 7,713` (**100.0%** identical `str` references)
- `precise_ingredients`: `1,372 / 1,372` (**100.0%** identical `str` references)
- `synonyms`: `7,263 / 7,263` (**100.0%** identical `str` references)

**Key Python Insight:** In CPython, `tuple(buffer.product_ref_concept.get(rxcui, []))` does **not** copy string characters. It allocates only a compact array of 8-byte pointers pointing to the exact `str` objects already owned by `KnowledgeBuffer`. So **memory is not double-stored for string data** — only the outer container pointers (`~539 KB`) are duplicated.

> **Bonus Observation:** If memory optimization ever matters in `DDIFetcher`, `surface_profiles` (`0.53 MB`) is the wrong target. `97.8%` of `DDIFetcher`'s RAM comes from `partner_lookup` (`15.33 MB`) and `potential_positive_root_pairs` (`11.38 MB`, where >99% of root pairs duplicate `ddi_loader` keys).

---

## 3. Why Does `EntitySurfaceProfile` Exist Today?

Inspecting [`ddi_fetcher.py`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/fetchers/ddi_fetcher.py#L69-L110) and [`models.py`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/models.py#L79-L93), `EntitySurfaceProfile` currently serves **four** purposes — two are **critical domain logic**, and two are **historical convenience**:

### 3.1 Critical Domain Guard: Strict `PIN` Surface Isolation (Issue #5)
Stage 1 (`loaders/concepts.py`) loads `precise_ref_concept` directly from `rx_norm_precise_ingredient.csv` **before** knowing which `PIN`s participate independently in DDInter 2.0.

As a result, `buffer.precise_ref_concept[in_cui]` contains **active DDI-participating `PIN`s** as surface aliases for their parent `IN`! Our live audit confirms **50 parent `IN`s** in the vocabulary have participating `PIN`s (**6 active in DDInter**, **44 non-active**):

| Active Parent `IN` RxCUI | Parent `IN` Name | Participating `PIN`s Stripped by `EntitySurfaceProfile` | Why Raw `precise_ref_concept` Would Corrupt Ground Truth |
| :--- | :--- | :--- | :--- |
| `5492` | `hydrocortisone` | `hydrocortisone butyrate` | `hydrocortisone + ciprofloxacin` = **Major**, whereas `hydrocortisone butyrate + ciprofloxacin` = **Unknown** |
| `224905` | `trastuzumab` | `ado-trastuzumab emtansine`, `trastuzumab deruxtecan` | `trastuzumab + warfarin` = **Moderate**, whereas `ado-trastuzumab emtansine + warfarin` = **Major** |
| `6057` | `isosorbide` | `isosorbide mononitrate` | `isosorbide mononitrate + ibuprofen` interacts; parent `isosorbide + ibuprofen` has no DDInter record |
| `1797118` | `dotatate` | `lutetium Lu 177 dotatate` | Radiopharmaceutical `PIN` has distinct DDI profile from base chelator |
| `1552337` | `netupitant` | `fosnetupitant` | Prodrug `PIN` tracked independently in DDInter |
| `8703` | `fenofibrate` | `fenofibric acid` | Active metabolite `PIN` tracked independently in DDInter |

Additionally, for `PIN` entities (`tty == "PIN"`), `EntitySurfaceProfile` enforces:
- `precise_ingredients = ()` (never inherit sibling `PIN`s)
- `brands = buffer.brand_ref_concept.get(rxcui, [])` only (never fall back to parent `IN` brands, e.g., preventing Moderna's `Mnexspike` from leaking onto Pfizer's `BNT162b2` `PIN 2468230`).

### 3.2 Typed 5-Dict Facade for Downstream Samplers
Without an aggregator object, every Stage 3 sampler (`stage_3` Mixed, `stage_4` High-Level) would need to query **5 separate `KnowledgeBuffer` dictionaries** per drug:
1. `buffer.rxcui_to_substance_concept[rxcui]` (for `canonical_name`, `tty`)
2. `buffer.brand_ref_concept.get(rxcui, [])`
3. `buffer.product_ref_concept.get(rxcui, [])`
4. `buffer.precise_ref_concept.get(rxcui, [])` *(plus PIN-exclusion filtering!)*
5. `buffer.synonym_ref_concept.get(rxcui, [])`

### 3.3 Precomputed `has_non_canonical` Check for `iter_ddi_pairs(require_rich_surface=True)`
In [`ddi_fetcher.py:219-238`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/fetchers/ddi_fetcher.py#L219-L238), `iter_ddi_pairs(require_rich_surface=True)` scans `133,455` pairs and checks `prof_a.has_non_canonical and prof_b.has_non_canonical` (`1,578 / 1,606` participants have non-canonical forms).

### 3.4 Immutability Wrapper (`list[str]` -> `tuple[str, ...]`)
`KnowledgeBuffer` currently exposes mutable `dict[str, list[str]]` maps; `EntitySurfaceProfile` converts them into immutable `tuple[str, ...]` fields on a frozen dataclass.

---

## 4. The Real Problem: Architectural Coupling & Split-Brain Risk

Even though `539 KB` is not a memory crisis, **your intuition is 100% right that keeping `surface_profiles` inside `DDIFetcher` is an architectural flaw.** There are three concrete engineering problems with the current design:

### Problem 1: Violates Your `Architecture Dependencies` Diagram
Look at your target architecture in [`adjusment-fetcher.md`](file:///home/dhanar/Projects/evaluation-ddi-rag/adjusment-fetcher.md#L97-L105):

```mermaid
flowchart LR
    subgraph Intended["Intended Architecture (adjusment-fetcher.md)"]
        direction LR
        F1["DDIFetcher"] --> S1["substance_loader"]
        F1 --> D1["ddi_loader"]
        ST1["STAGES (stage_1..4)"] --> F1
        ST1 --> R1["REF (brand / product / precise)"]
    end

    subgraph Actual["Current Code (ddi_fetcher.py:69-110)"]
        direction LR
        F2["DDIFetcher"] --> S2["substance_loader"]
        F2 --> D2["ddi_loader"]
        F2 -. "Hidden Coupling!" .-> R2["REF (brand / product / precise / synonym)"]
    end
```

`DDIFetcher` is supposed to be a **pure DDI pairing & substance lookup engine** (`fetcher --> substance`, `fetcher --> ddi`). Pre-building `surface_profiles` inside `DDIFetcher.from_buffer()` breaks that boundary by secretly pulling `REF` into Stage 2.

### Problem 2: Split-Brain "Two Sources of Truth" Bug Hazard
Right now, both of these exist simultaneously in memory:
- `buffer.precise_ref_concept["224905"]` -> **contains** `"ado-trastuzumab emtansine"` (UNSAFE raw data)
- `ddi_fetcher.surface_profiles["224905"].precise_ingredients` -> **excludes** `"ado-trastuzumab emtansine"` (SAFE sanitized data)

If Stage 3 (`stage_3` / `stage_4`) reads directly from `REF` (`buffer.product_ref_concept`, `buffer.brand_ref_concept`, `buffer.precise_ref_concept`) — exactly as your diagram prescribes (`STAGES --> REF`) — **it will silently bypass the Issue #5 PIN isolation filter and corrupt ground truth!**

### Problem 3: Copy-Pasted Logic Inside `ddi_fetcher.py`
Compare [`ddi_fetcher.py:70-110`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/fetchers/ddi_fetcher.py#L70-L110) (`from_buffer`) vs. [`ddi_fetcher.py:248-284`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/fetchers/ddi_fetcher.py#L248-L284) (`get_surface_profile`):
- Both blocks repeat the exact same 30 lines of `tty`, `canonical_name`, `participant_pin_names`, and `EntitySurfaceProfile(...)` construction.
- `from_buffer()` eagerly populates `1,606` participants in `surface_profiles`, while `get_surface_profile()` lazily computes profiles for the other `16,771` substances on demand.

---

## 5. Recommendations ("What Do You Think?")

Let's compare the three realistic engineering paths:

### Option 1: Keep `surface_profiles` in `DDIFetcher` (Status Quo)
- **Pros:** Zero code changes now; `539 KB` overhead is negligible.
- **Cons:** Leaves `DDIFetcher` coupled to `REF`; keeps the split-brain hazard between raw `buffer.precise_ref_concept` and sanitized `surface_profiles`; keeps duplicated code inside `ddi_fetcher.py`.
- **Verdict:** Works short-term, but drifts from your clean `STAGES --> REF` architecture.

### Option 2: Delete `EntitySurfaceProfile` & Read Raw `buffer.*_ref_concept` Directly in Stage 3
- **Pros:** Removes `539 KB` and decouples `DDIFetcher` from `REF`.
- **Cons:** **Unsafe unless `precise_ref_concept` is sanitized first!** Without sanitization, reading `buffer.precise_ref_concept` directly re-introduces Issue #5 PIN ground-truth leakage on the 6 active parent `IN`s (and 44 non-active parent `IN`s). Also forces Stage 3 samplers to repeat 5-dict boilerplate.
- **Verdict:** **Do not do this naively.**

### Option 3 (Recommended): Sanitize `REF` in Stage 1 + Decouple `DDIFetcher` + Zero-Cache `SurfaceResolver` (or On-Demand `EntitySurfaceProfile`)

This gives you the **best of both worlds**: 100% alignment with your `Architecture Dependencies` diagram, **zero** container duplication, **zero** split-brain risk, and **100%** preservation of Issue #5 PIN safety:

1. **Sanitize `precise_ref_concept` once inside `KnowledgeBuffer.from_config()` (Stage 1):**
   - Look at [`loaders/buffer.py:61-70`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/loaders/buffer.py#L61-L70): `KnowledgeBuffer.from_config()` **already loads `ddi_result` right after `concepts_result`**.
   - At that exact point, Stage 1 already knows the `ddi_participants` set (`1,606` RxCUIs). Stripping participating `PIN` names from `precise_ref_concept` right there guarantees there is **only ONE source of truth** — `buffer.precise_ref_concept` is safe everywhere!
   - *(Bonus Python polish)*: Store `brand_ref_concept`, `product_ref_concept`, `precise_ref_concept`, and `synonym_ref_concept` as `dict[str, tuple[str, ...]]` instead of `dict[str, list[str]]` in `KnowledgeBuffer` — immutable by construction and actually reduces `KnowledgeBuffer` RAM slightly (no list over-allocation buffers).

2. **Remove `surface_profiles` from `DDIFetcher` (Stage 2):**
   - `DDIFetcher` becomes **100% pure** to `ddi_loader` and `substance_loader`, matching your diagram (`fetcher --> substance`, `fetcher --> ddi`) with **zero** dependency on `REF`!
   - Move `require_rich_surface` filtering out of `DDIFetcher.iter_ddi_pairs()` into Stage 3 (`stage_3` Mixed / `stage_4` High-Level), where surface richness is actually a sampling concern.

3. **Keep `EntitySurfaceProfile` as a Lightweight On-Demand DTO (NOT a Pre-Cached Dict) via a Thin `REF` Helper for Stage 3:**
   - Provide a small, stateless `SurfaceConceptResolver` (or helper on `KnowledgeBuffer` / `ref` module) used directly by `STAGES` (`STAGES --> REF`):
     ```python
     # Zero pre-cached dict, zero tuple copying (if KnowledgeBuffer stores tuples!)
     def get_surface_profile(buffer: KnowledgeBuffer, rxcui: str) -> EntitySurfaceProfile:
         concept = buffer.rxcui_to_substance_concept.get(rxcui)
         tty = concept.tty if concept is not None else "IN"
         return EntitySurfaceProfile(
             rxcui=rxcui,
             canonical_name=concept.name if concept is not None else "",
             tty=tty,
             root_in_rxcui=buffer.pin_to_in_rxcui.get(rxcui, rxcui),
             brands=buffer.brand_ref_concept.get(rxcui, ()),
             products=buffer.product_ref_concept.get(rxcui, ()),
             precise_ingredients=buffer.precise_ref_concept.get(rxcui, ()) if tty == "IN" else (),
             synonyms=buffer.synonym_ref_concept.get(rxcui, ()),
         )
     ```
   - Notice what happens here:
     - **0 KB** pre-allocated `surface_profiles` dict in `DDIFetcher`.
     - **0** tuple copies per lookup (`buffer.*_ref_concept` already holds immutable `tuple[str, ...]`).
     - **Single Source of Truth:** Direct access to `buffer.brand_ref_concept` / `product_ref_concept` / `precise_ref_concept` AND `get_surface_profile()` return the **exact same sanitized data**.
     - **1-to-1 Architecture Match:** `DDIFetcher` only touches `substance_loader` + `ddi_loader`; `STAGES` talk to `DDIFetcher` for pairs and `REF` for surface forms.

---

## 6. Summary Decision Matrix

| Criteria | Option 1 (Keep in `DDIFetcher`) | Option 2 (Raw `REF` Only) | Option 3 (Sanitized `REF` + Decoupled `DDIFetcher`) |
| :--- | :---: | :---: | :---: |
| Memory overhead of surface cache | `539 KB` (tiny) | `0 KB` | `0 KB` |
| String payload duplication | `0 B` (shared) | `0 B` | `0 B` |
| Matches `Architecture Dependencies` diagram | No (`fetcher -> REF` leak) | Yes | **Yes (1-to-1)** |
| Preserves Issue #5 `PIN` isolation safely | Only if Stage 3 avoids raw `REF` | **No (breaks isolation!)** | **Yes (enforced at single source)** |
| Eliminates code duplication in `ddi_fetcher.py` | No | Yes | **Yes** |
| Ergonomic typed API for Stage 3 samplers | Yes | No (5-dict boilerplate) | **Yes (zero-copy on-demand DTO)** |
