# Topology Filtering & Cross-Stage Deduplication (`_topology_filter.md`)

## Question

> As Senior Python Engineer, please explain to me, what is `pair_filter`, and `exclude_group_keys` in `_topology.py`? And from what I see, is it not used in any stages?

---

## Answer

Both `pair_filter` and `exclude_group_keys` in [`_topology.py`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py) are **dependency-injection hooks** designed to keep the shared graph-sampling engine decoupled from stage-specific surface-form rules and cross-stage pipeline orchestration.

---

### 1. `pair_filter: Callable[[str, str], bool] | None = None`

#### What It Is
A predicate callback `(rxcui_a, rxcui_b) -> bool` used to filter candidate interacting pairs yielded by `ddi_fetcher.iter_ddi_pairs()` **before** severity bucketing, deterministic shuffling, and quota selection.

- Defined and applied in:
  - `sample_stratified_pairs`: parameter at [`_topology.py:82`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L82), evaluated at [`_topology.py:104-105`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L104-L105).
  - `sample_one_interaction_multi`: parameter at [`_topology.py:222`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L222), evaluated at [`_topology.py:242-243`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L242-L243).

#### Why It Exists
`_topology.py` depends only on `DDIFetcher` (the DDI graph) and has zero dependency on `SurfaceAssigner` (Brand, Product, Synonym reference tables). Injecting `pair_filter` applies the Strategy/Predicate pattern so each stage can enforce its own surface-form eligibility rules without polluting the topology layer with `SurfaceAssigner` logic.

#### Is It Used in the Stages?
**Yes.** It is actively passed by Stages 3 and 4, and intentionally set to `None` in Stage 1:

| Stage | `pair_filter` Usage | Rationale |
| :--- | :--- | :--- |
| **Stage 1** ([`one_interaction.py:50`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/one_interaction.py#L50), [`L63`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/one_interaction.py#L63)) | `pair_filter=None` | Canonical names only — 100% of `ddi_loader` pairs are eligible. |
| **Stage 3** ([`mixed_complexity.py:58-61`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/mixed_complexity.py#L58-L61)) | `lambda a, b: sa.can_support_mixed_non_canonical(a) or sa.can_support_mixed_non_canonical(b)` | For $N = 2$ pairs, at least one drug must support a non-canonical form (`Brand`, `Product`, or `Synonym`) while the other holds the `Canonical` slot. *(For $N > 2$ at [`L74-L79`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/mixed_complexity.py#L74-L79), it leaves `pair_filter=None` and uses `group_filter` instead because the $\ge N - 1$ rule depends on the entire group including distractors.)* |
| **Stage 4** ([`high_level.py:66`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/high_level.py#L66), [`L79`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/high_level.py#L79)) | `lambda a, b: is_eligible(a) and is_eligible(b)` | 100% of entities in Stage 4 must support non-canonical / counterfactual surface forms, so **both** interacting drugs must qualify. |

*(Note: Stage 2 / `sample_chained_topologies` does not take `pair_filter` because it traverses node-by-node from hubs using `substance_filter: Callable[[str], bool] | None` instead.)*

---

### 2. `exclude_group_keys: AbstractSet[frozenset[str]] | None = None`

#### What It Is
An optional blacklist of already-sampled drug combinations, where each entry is an order-independent `frozenset[str]` of RxCUIs (e.g., `frozenset({"11289", "1191"})`), checked in $O(1)$ before accepting a candidate group.

- Checked in all three topology samplers:
  - `sample_stratified_pairs` ([`_topology.py:83`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L83), [`L102-L103`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L102-L103))
  - `sample_one_interaction_multi` ([`_topology.py:225`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L225), [`L313-L317`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L313-L317))
  - `sample_chained_topologies` ([`_topology.py:416`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L416), [`L460-L464`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L460-L464), [`L537-L541`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L537-L541), [`L633-L636`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/_topology.py#L633-L636))

#### Why This Type Signature?
- **`frozenset[str]`**: Hashable and order-independent (`frozenset({a, b}) == frozenset({b, a})`), enabling $O(1)$ membership checks regardless of drug ordering.
- **`AbstractSet[...]`** (`collections.abc.Set`): Follows Python typing best practices for read-only set parameters — callers can pass a mutable `set`, an immutable `frozenset`, or a `dict.keys()` view without the function ever mutating it.

#### Why It Exists
To enforce **cross-stage disjointness** (preventing data leakage or duplicate drug combinations across evaluation tiers). When Stages 1–4 are executed sequentially in a dataset-generation pipeline, the orchestrator accumulates the RxCUI sets produced by earlier stages and passes them into `exclude_group_keys` for subsequent stages so Stage 3 or Stage 4 won't sample the exact same drug group already emitted by Stage 1 or Stage 2.

#### Why It Looks Unused Right Now
1. **It is already wired through every stage's public `.sample()` signature** and forwarded to `_topology.py`:
   - [`one_interaction.py:38`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/one_interaction.py#L38) (`L51`, `L66`)
   - [`chained_interaction.py:38`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/chained_interaction.py#L38) (`L54`)
   - [`mixed_complexity.py:45`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/mixed_complexity.py#L45) (`L62`, `L80`, `L98`)
   - [`high_level.py:48`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/high_level.py#L48) (`L67`, `L82`, `L97`)
2. **No production pipeline orchestrator in `src/` invokes all 4 stages together yet** ([`cli.py`](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/cli.py) currently only implements the `summary` subcommand).
3. **Currently, the only caller populating `exclude_group_keys` is the pipeline integration test** in [`tests/test_stage3_stages.py:377-399`](file:///home/dhanar/Projects/evaluation-ddi-rag/tests/test_stage3_stages.py#L377-L399):

```python
s1_groups = OneInteractionSampler(ddi_fetcher, config).sample()
s1_keys = {frozenset(e.rxcui for e in g.entities) for g in s1_groups}

s3_groups = MixedComplexitySampler(ddi_fetcher, surface_assigner, config).sample(
    exclude_group_keys=s1_keys
)
s3_keys = {frozenset(e.rxcui for e in g.entities) for g in s3_groups}

assert s1_keys.isdisjoint(s3_keys)
```

In short, `exclude_group_keys` is not dead code — it is an **orchestrator-facing contract** already plumbed across all four stages, waiting for the top-level pipeline/CLI runner that executes Stages 1–4 end-to-end.
