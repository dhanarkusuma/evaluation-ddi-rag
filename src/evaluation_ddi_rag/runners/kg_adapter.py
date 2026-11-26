from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from evaluation_ddi_rag.config import AdapterConfig, AdapterMode
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.runners.base import PairStatus, RetrievalResult

_INLINE_KG_BATCH_SCRIPT = """
import json, sys, time
from pathlib import Path
from ddi_qa.context_builder import ContextBuilder, ContextBuilderConfig
from ddi_qa.retriever.retriever import Retriever

cfg = json.loads(sys.argv[1])
bench_path = Path(cfg["benchmark_path"])
out_path = Path(cfg["output_path"])
limit = cfg.get("limit")
out_path.parent.mkdir(parents=True, exist_ok=True)

done_ids = set()
if out_path.exists():
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done_ids.add(json.loads(line).get("query_id"))

retriever = Retriever()
retriever.initialize()
builder = ContextBuilder(config=ContextBuilderConfig(include_question=True, indicate_no_ddi=True))

count = 0
with bench_path.open("r", encoding="utf-8") as fin, out_path.open("a", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        if limit is not None and count >= int(limit):
            break
        count += 1
        item = json.loads(line)
        qid = item["query_id"]
        if qid in done_ids:
            continue
        query = item.get("user_query") or item.get("query") or ""
        scored_dict = None
        context_text = ""
        latency_ms = 0.0
        for attempt in range(1, 5):
            try:
                t0 = time.perf_counter()
                scored = retriever.retrieve(query)
                scored_dict = scored.to_dict()
                gt_dict = scored_dict.get("traversal_result", scored_dict)
                context_text = builder.build(gt_dict, question=query)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                break
            except Exception as err:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        row = {
            "query_id": qid,
            "base_group_id": item.get("base_group_id", ""),
            "query": query,
            "retrieval_output": scored_dict,
            "context_text": context_text,
            "retrieval_latency_ms": latency_ms,
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\\n")
        fout.flush()
        if count % 50 == 0:
            print(f"[kg-batch] Processed {count} queries...", flush=True)
"""


def _build_surface_to_rxcui_map(buffer: KnowledgeBuffer) -> dict[str, str]:
    """Build single-substance brand/product lowercase lookup map from `KnowledgeBuffer`."""
    mapping: dict[str, str] = {}
    for rxcui, brands in buffer.brand_ref_concept.items():
        for br in brands:
            if buffer.is_single_ingredient_brand(br):
                mapping.setdefault(br.lower(), rxcui)
    for rxcui, prods in buffer.product_ref_concept.items():
        for pr in prods:
            if " / " not in pr:
                mapping.setdefault(pr.lower(), rxcui)
    return mapping


def _resolve_kg_node_to_rxcui(
    identifier: str,
    name: str,
    buffer: KnowledgeBuffer | None,
    surface_map: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve a Neo4j graph node (`identifier` + `name`) to a canonical RxCUI if possible."""
    raw_id = identifier.strip()
    cleaned_id = raw_id
    for prefix in ("RXNORM-", "ING-", "PIN-", "rxnorm-", "ing-", "pin-"):
        if cleaned_id.startswith(prefix):
            cleaned_id = cleaned_id[len(prefix) :].strip()
            break

    if buffer is not None:
        if cleaned_id in buffer.substance_loader:
            return cleaned_id
        if cleaned_id in buffer.pin_to_in_rxcui:
            return buffer.pin_to_in_rxcui[cleaned_id]
        name_key = name.strip().lower()
        if name_key:
            cui = buffer.rxcui_substance_resolver.get(
                name_key
            ) or buffer.synonym_ref_loader.get(name_key)
            if cui:
                return cui
            if surface_map and name_key in surface_map:
                return surface_map[name_key]
        return None

    if cleaned_id.isdigit():
        return cleaned_id
    return None


def _is_ddi_node(node: Mapping[str, Any]) -> bool:
    ntype = str(node.get("type", "")).strip()
    nid = str(node.get("identifier", "")).strip()
    return (
        ntype in ("DDI", "DrugDrugInteraction")
        or nid.lower().startswith("ddi_")
        or nid.upper().startswith("DDI-")
    )


def _extract_pairs_from_reasoning_paths(
    paths: Sequence[Mapping[str, Any]],
    buffer: KnowledgeBuffer | None,
    surface_map: Mapping[str, str] | None,
) -> list[tuple[str, str]]:
    """Extract canonical `(rxcui_a, rxcui_b)` pairs connected to `DDI` nodes in `reasoning_paths`."""
    extracted: list[tuple[str, str]] = []
    seen_ddi_ids: set[str] = set()

    for path in paths:
        nodes = path.get("nodes") or ()
        rels = path.get("relationships") or ()
        node_by_id = {
            str(n.get("identifier", "")): n
            for n in nodes
            if isinstance(n, Mapping) and n.get("identifier") is not None
        }
        ddi_node = next(
            (n for n in nodes if isinstance(n, Mapping) and _is_ddi_node(n)),
            None,
        )
        if ddi_node is None:
            continue

        ddi_id = str(ddi_node.get("identifier", ""))
        if ddi_id and ddi_id in seen_ddi_ids:
            continue

        connected_ids: list[str] = []
        for rel in rels:
            if not isinstance(rel, Mapping):
                continue
            frm = str(rel.get("from", ""))
            to = str(rel.get("to", ""))
            if frm == ddi_id and to in node_by_id:
                connected_ids.append(to)
            elif to == ddi_id and frm in node_by_id:
                connected_ids.append(frm)

        unique_connected = list(OrderedDict.fromkeys(connected_ids))
        resolved_participants: list[str] = []
        for cid in unique_connected:
            cnode = node_by_id[cid]
            cui = _resolve_kg_node_to_rxcui(
                str(cnode.get("identifier", "")),
                str(cnode.get("name", "")),
                buffer,
                surface_map,
            )
            if cui and cui not in resolved_participants:
                resolved_participants.append(cui)

        if len(resolved_participants) >= 2:
            if ddi_id:
                seen_ddi_ids.add(ddi_id)
            a, b = resolved_participants[0], resolved_participants[1]
            extracted.append((a, b) if a < b else (b, a))

    return extracted


def _infer_pair_status(pair_traversal: Mapping[str, Any]) -> PairStatus:
    """Mirror `kg-ddi-qa` `ContextBuilder._format_pairwise_statuses` status decision."""
    unresolved = pair_traversal.get("unresolved_entities") or ()
    resolved = pair_traversal.get("resolved_entities") or ()
    entities = pair_traversal.get("entities") or ()
    if unresolved or len(resolved) < len(entities):
        return "UNRESOLVED_ENTITY"
    interactions = pair_traversal.get("interactions") or ()
    if any(
        isinstance(inter, Mapping) and bool(inter.get("found", False))
        for inter in interactions
    ):
        return "DDI_FOUND"
    return "NO_DDI_FOUND_IN_RETRIEVAL"


def parse_kg_traversal_payload(
    payload: Mapping[str, Any],
    *,
    context_text: str | None = None,
    retrieval_latency_ms: float | None = None,
    buffer: KnowledgeBuffer | None = None,
) -> RetrievalResult:
    """Convert a `kg-ddi-qa` `ScoredRetrievalResult` / `GraphTraversalResult` dict into `RetrievalResult`."""
    if (
        "retrieved_pairs" in payload
        and "context_text" in payload
        and "retrieval_output" not in payload
        and "traversal_result" not in payload
    ):
        return RetrievalResult.from_dict(payload)

    outer = payload.get("retrieval_output")
    scored_dict: Mapping[str, Any] = outer if isinstance(outer, Mapping) else payload
    traversal: Mapping[str, Any] = (
        scored_dict.get("traversal_result")
        if isinstance(scored_dict.get("traversal_result"), Mapping)
        else scored_dict
    )  # type: ignore[assignment]

    surface_map = _build_surface_to_rxcui_map(buffer) if buffer is not None else None

    # 1. Collect linked RxCUIs & unresolved mentions
    linked_set: list[str] = []
    seen_linked: set[str] = set()

    def _add_linked(cui: str | None) -> None:
        if cui and cui not in seen_linked:
            seen_linked.add(cui)
            linked_set.append(cui)

    for re_ent in traversal.get("resolved_entities") or ():
        if isinstance(re_ent, Mapping):
            _add_linked(
                _resolve_kg_node_to_rxcui(
                    str(re_ent.get("identifier", "")),
                    str(re_ent.get("name", "")),
                    buffer,
                    surface_map,
                )
            )

    all_paths: list[Mapping[str, Any]] = [
        p for p in (traversal.get("reasoning_paths") or ()) if isinstance(p, Mapping)
    ]
    pairwise_list: list[Mapping[str, Any]] = [
        pr
        for pr in (traversal.get("pairwise_results") or ())
        if isinstance(pr, Mapping)
    ]
    for pr in pairwise_list:
        for re_ent in pr.get("resolved_entities") or ():
            if isinstance(re_ent, Mapping):
                _add_linked(
                    _resolve_kg_node_to_rxcui(
                        str(re_ent.get("identifier", "")),
                        str(re_ent.get("name", "")),
                        buffer,
                        surface_map,
                    )
                )
        for p in pr.get("reasoning_paths") or ():
            if isinstance(p, Mapping):
                all_paths.append(p)

    for p in all_paths:
        for n in p.get("nodes") or ():
            if isinstance(n, Mapping) and str(n.get("type", "")) in (
                "Ingredient",
                "PreciseIngredient",
            ):
                _add_linked(
                    _resolve_kg_node_to_rxcui(
                        str(n.get("identifier", "")),
                        str(n.get("name", "")),
                        buffer,
                        surface_map,
                    )
                )

    unresolved_list: list[str] = []
    seen_unres: set[str] = set()
    for ue in traversal.get("unresolved_entities") or ():
        s_ue = str(ue).strip()
        if s_ue and s_ue not in seen_unres:
            seen_unres.add(s_ue)
            unresolved_list.append(s_ue)
    for pr in pairwise_list:
        for ue in pr.get("unresolved_entities") or ():
            s_ue = str(ue).strip()
            if s_ue and s_ue not in seen_unres:
                seen_unres.add(s_ue)
                unresolved_list.append(s_ue)

    # 2. Extract retrieved DDI pairs
    pair_candidates = _extract_pairs_from_reasoning_paths(all_paths, buffer, surface_map)

    # Fallback when interaction found=True without explicit reasoning_paths on a 2-drug result
    sources_to_check = pairwise_list if pairwise_list else [traversal]
    for sub_tr in sources_to_check:
        has_found = any(
            isinstance(i, Mapping) and bool(i.get("found", False))
            for i in (sub_tr.get("interactions") or ())
        )
        if has_found and not (sub_tr.get("reasoning_paths") or ()):
            sub_cuis: list[str] = []
            for re_ent in sub_tr.get("resolved_entities") or ():
                if isinstance(re_ent, Mapping):
                    cui = _resolve_kg_node_to_rxcui(
                        str(re_ent.get("identifier", "")),
                        str(re_ent.get("name", "")),
                        buffer,
                        surface_map,
                    )
                    if cui and cui not in sub_cuis:
                        sub_cuis.append(cui)
            if len(sub_cuis) == 2:
                a, b = sub_cuis[0], sub_cuis[1]
                pair_candidates.append((a, b) if a < b else (b, a))

    dedup_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for pair in pair_candidates:
        if pair[0] != pair[1] and pair not in seen_pairs:
            seen_pairs.add(pair)
            dedup_pairs.append(pair)

    # 3. Extract per-pair status dictionary
    pairwise_statuses: dict[tuple[str, str], PairStatus] = {}
    status_sources = pairwise_list if pairwise_list else [traversal]
    for sub_tr in status_sources:
        p_status = _infer_pair_status(sub_tr)
        resolved_cuis: list[str] = []
        for re_ent in sub_tr.get("resolved_entities") or ():
            if isinstance(re_ent, Mapping):
                cui = _resolve_kg_node_to_rxcui(
                    str(re_ent.get("identifier", "")),
                    str(re_ent.get("name", "")),
                    buffer,
                    surface_map,
                )
                if cui and cui not in resolved_cuis:
                    resolved_cuis.append(cui)
        if len(resolved_cuis) >= 2:
            a, b = resolved_cuis[0], resolved_cuis[1]
            key = (a, b) if a <= b else (b, a)
            pairwise_statuses[key] = p_status
        else:
            ents = [str(x).strip() for x in (sub_tr.get("entities") or ()) if str(x).strip()]
            if len(ents) >= 2:
                a, b = ents[0], ents[1]
                key = (a, b) if a <= b else (b, a)
                pairwise_statuses[key] = p_status

    final_context = (
        context_text
        if context_text is not None
        else str(payload.get("context_text") or payload.get("context") or "")
    )
    final_latency = (
        retrieval_latency_ms
        if retrieval_latency_ms is not None
        else float(payload.get("retrieval_latency_ms", 0.0))
    )

    raw_metadata: dict[str, Any] = {
        "status": scored_dict.get("status"),
        "entities": list(traversal.get("entities") or ()),
        "resolved_entities": list(traversal.get("resolved_entities") or ()),
    }
    if "score" in scored_dict and scored_dict["score"] is not None:
        raw_metadata["score"] = scored_dict["score"]
    if "feature_scores" in scored_dict and scored_dict["feature_scores"] is not None:
        raw_metadata["feature_scores"] = scored_dict["feature_scores"]

    return RetrievalResult(
        context_text=final_context,
        retrieved_pairs=tuple(dedup_pairs),
        retrieval_latency_ms=final_latency,
        linked_rxcuis=tuple(linked_set),
        unresolved_mentions=tuple(unresolved_list),
        pairwise_statuses=pairwise_statuses,
        raw_metadata=raw_metadata,
    )


def _build_kg_subprocess_env(config: AdapterConfig | None) -> dict[str, str]:
    """Construct child subprocess environment with optional KG query-processing overrides."""
    env = dict(os.environ)
    if config is None:
        return env
    if config.kg_recognition_method:
        env["QUERY_PROCESSING_RECOGNITION_METHOD"] = config.kg_recognition_method
    if config.kg_langextract_model_id:
        env["QUERY_PROCESSING_LANGEXTRACT_MODEL_ID"] = config.kg_langextract_model_id
    if config.kg_langextract_api_key:
        env["QUERY_PROCESSING_LANGEXTRACT_API_KEY"] = config.kg_langextract_api_key
        env["LANGEXTRACT_API_KEY"] = config.kg_langextract_api_key
        if (config.kg_langextract_model_id or "").startswith(("gpt-", "o1", "o3", "o4")):
            env.setdefault("OPENAI_API_KEY", config.kg_langextract_api_key)
    return env


def run_kg_batch_retrieval(
    *,
    benchmark_path: Path,
    output_path: Path,
    repo_dir: Path,
    limit: int | None = None,
    config: AdapterConfig | None = None,
    timeout_seconds: float | None = None,
) -> Path:
    """Execute zero-cold-start batch retrieval inside `../kg-ddi-qa`'s `uv` environment."""
    cfg_payload = json.dumps(
        {
            "benchmark_path": str(benchmark_path.resolve()),
            "output_path": str(output_path.resolve()),
            "limit": limit,
        }
    )
    subprocess.run(
        [
            "uv",
            "--directory",
            str(repo_dir.resolve()),
            "run",
            "python",
            "-c",
            _INLINE_KG_BATCH_SCRIPT,
            cfg_payload,
        ],
        env=_build_kg_subprocess_env(config),
        check=True,
        timeout=timeout_seconds,
    )
    return output_path


class KGDDIAdapter:
    """Retrieval adapter for `kg-ddi-qa` preserving native `ContextBuilder` output verbatim."""

    system_name: str = "kg_ddi"

    def __init__(
        self,
        *,
        config: AdapterConfig | None = None,
        buffer: KnowledgeBuffer | None = None,
        mode: AdapterMode | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.config = config or AdapterConfig()
        self.buffer = buffer
        self.mode: AdapterMode = mode or self.config.kg_mode
        self.cache_path = cache_path or self.config.kg_cache_path

        self._cache_by_query_id: dict[str, RetrievalResult] = {}
        self._cache_by_group_id: dict[str, RetrievalResult] = {}
        self._cache_by_query_text: dict[str, RetrievalResult] = {}
        self._cache_loaded = False

    def _ensure_cache_loaded(self) -> None:
        if self._cache_loaded:
            return
        if self.cache_path is None or not self.cache_path.is_file():
            raise FileNotFoundError(
                f"KGDDIAdapter in 'jsonl' mode requires an existing cache_path, got: {self.cache_path}"
            )
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                result = parse_kg_traversal_payload(row, buffer=self.buffer)
                qid = str(row.get("query_id", "")).strip()
                gid = str(row.get("base_group_id", "")).strip()
                qtext = str(row.get("user_query") or row.get("query") or "").strip()
                if qid:
                    self._cache_by_query_id[qid] = result
                if gid:
                    self._cache_by_group_id[gid] = result
                if qtext:
                    self._cache_by_query_text[qtext] = result
        self._cache_loaded = True

    def retrieve(
        self,
        query: str,
        *,
        query_id: str | None = None,
        base_group_id: str | None = None,
    ) -> RetrievalResult:
        """Retrieve native KG context (`Nodes`, `Edges`, `Interactions`, `Pairwise Status`)."""
        if self.mode == "jsonl":
            self._ensure_cache_loaded()
            if query_id and query_id in self._cache_by_query_id:
                return self._cache_by_query_id[query_id]
            if base_group_id and base_group_id in self._cache_by_group_id:
                return self._cache_by_group_id[base_group_id]
            q_clean = query.strip()
            if q_clean in self._cache_by_query_text:
                return self._cache_by_query_text[q_clean]
            raise KeyError(
                f"Query not found in KG JSONL cache ({self.cache_path}): "
                f"query_id={query_id!r}, base_group_id={base_group_id!r}, query={q_clean!r}"
            )

        if self.mode == "http":
            if not self.config.kg_base_url:
                raise ValueError(
                    "KGDDIAdapter: KG_RAG_BASE_URL is required when mode='http'."
                )
            t0 = time.perf_counter()
            resp = httpx.post(
                self.config.kg_base_url,
                json={"query": query},
                timeout=self.config.timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
            elapsed_ms = float(
                payload.get("retrieval_latency_ms")
                or (time.perf_counter() - t0) * 1000.0
            )
            return parse_kg_traversal_payload(
                payload, retrieval_latency_ms=elapsed_ms, buffer=self.buffer
            )

        # CLI mode: chain `ddi-qa retriever --format json` -> `ddi-qa context-builder`
        repo = str(self.config.kg_repo_dir.resolve())
        with tempfile.NamedTemporaryFile(
            mode="w+", suffix=".json", delete=True, encoding="utf-8"
        ) as tmp:
            t0 = time.perf_counter()
            subprocess.run(
                [
                    "uv",
                    "--directory",
                    repo,
                    "run",
                    "ddi-qa",
                    "retriever",
                    query,
                    "--format",
                    "json",
                    "--output-file",
                    tmp.name,
                    "--log-level",
                    "ERROR",
                ],
                capture_output=True,
                text=True,
                check=True,
                env=_build_kg_subprocess_env(self.config),
                timeout=self.config.timeout_seconds,
            )
            ctx_proc = subprocess.run(
                [
                    "uv",
                    "--directory",
                    repo,
                    "run",
                    "ddi-qa",
                    "context-builder",
                    "--input-file",
                    tmp.name,
                    "--question",
                    query,
                    "--log-level",
                    "ERROR",
                ],
                capture_output=True,
                text=True,
                check=True,
                env=_build_kg_subprocess_env(self.config),
                timeout=self.config.timeout_seconds,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            scored_json = json.loads(Path(tmp.name).read_text(encoding="utf-8"))
            context_text = ctx_proc.stdout.strip()
            return parse_kg_traversal_payload(
                scored_json,
                context_text=context_text,
                retrieval_latency_ms=elapsed_ms,
                buffer=self.buffer,
            )
