from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from evaluation_ddi_rag.config import AdapterConfig, AdapterMode
from evaluation_ddi_rag.runners.base import RetrievalResult

_INLINE_DDI_RAG_SINGLE_SCRIPT = """
import json, sys
from ddi_rag.rag.config import get_rag_settings
from ddi_rag.rag.pipeline import RAGPipeline, build_retrieval_pipeline
from ddi_rag.rag.prompts import format_docs_for_context

payload = json.loads(sys.argv[1])
settings = get_rag_settings(
    KNOWLEDGE_LEVEL=payload["knowledge_level"],
    DENSE_TOP_K=payload["dense_top_k"],
    BM25_TOP_K=payload["bm25_top_k"],
    RERANK_TOP_N=payload["rerank_top_n"],
)
pipeline = build_retrieval_pipeline(settings=settings, allow_mock=payload.get("allow_mock", False))
if hasattr(pipeline, "retrieve_with_trace"):
    trace = pipeline.retrieve_with_trace(payload["query"])
    out = trace.model_dump()
else:
    docs = pipeline.retrieve(payload["query"])
    infos = RAGPipeline.docs_to_document_infos(docs)
    out = {
        "query": payload["query"],
        "reranked_documents": [d.model_dump() for d in infos],
        "stage_timings_ms": {},
        "total_latency_ms": 0.0,
    }
out["context_text"] = (
    format_docs_for_context(
        [
            type("Doc", (), {"page_content": d["text"], "metadata": {**d.get("metadata", {}), "doc_id": d["doc_id"], "doc_level": d.get("doc_level", ""), "doc_type": d.get("doc_type", "")}})()
            for d in out["reranked_documents"]
        ]
    )
)
print(json.dumps(out, ensure_ascii=False))
"""

_INLINE_DDI_RAG_BATCH_SCRIPT = """
import json, sys, time
from pathlib import Path
from ddi_rag.rag.config import get_rag_settings
from ddi_rag.rag.pipeline import RAGPipeline, build_retrieval_pipeline
from ddi_rag.rag.prompts import format_docs_for_context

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

settings = get_rag_settings(
    KNOWLEDGE_LEVEL=cfg["knowledge_level"],
    DENSE_TOP_K=cfg["dense_top_k"],
    BM25_TOP_K=cfg["bm25_top_k"],
    RERANK_TOP_N=cfg["rerank_top_n"],
)
pipeline = build_retrieval_pipeline(settings=settings, allow_mock=cfg.get("allow_mock", False))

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
        raw = None
        latency_ms = 0.0
        for attempt in range(1, 5):
            try:
                t0 = time.perf_counter()
                if hasattr(pipeline, "retrieve_with_trace"):
                    trace = pipeline.retrieve_with_trace(query)
                    raw = trace.model_dump()
                    latency_ms = raw.get("total_latency_ms") or (time.perf_counter() - t0) * 1000.0
                else:
                    docs = pipeline.retrieve(query)
                    infos = RAGPipeline.docs_to_document_infos(docs)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    raw = {
                        "query": query,
                        "reranked_documents": [d.model_dump() for d in infos],
                        "stage_timings_ms": {},
                        "total_latency_ms": latency_ms,
                    }
                break
            except Exception as err:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        raw["context_text"] = format_docs_for_context(
            [
                type("Doc", (), {"page_content": d["text"], "metadata": {**d.get("metadata", {}), "doc_id": d["doc_id"], "doc_level": d.get("doc_level", ""), "doc_type": d.get("doc_type", "")}})()
                for d in raw["reranked_documents"]
            ]
        )
        raw["query_id"] = qid
        raw["base_group_id"] = item.get("base_group_id", "")
        raw["total_latency_ms"] = latency_ms
        fout.write(json.dumps(raw, ensure_ascii=False) + "\\n")
        fout.flush()
        if count % 50 == 0:
            print(f"[hybrid-batch] Processed {count} queries...", flush=True)
"""


def format_k2_documents_for_context(docs: Sequence[Mapping[str, Any]]) -> str:
    """Format retrieved `K2` documents identically to `ddi_rag.rag.prompts.format_docs_for_context`."""
    if not docs:
        return "No relevant grounding documents found."

    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        raw_meta = doc.get("metadata")
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        doc_id = str(doc.get("doc_id") or meta.get("doc_id") or f"doc_{idx}")
        doc_level = str(doc.get("doc_level") or meta.get("doc_level") or "N/A")
        doc_type = str(doc.get("doc_type") or meta.get("doc_type") or "N/A")
        body = str(doc.get("text") or doc.get("page_content") or "").strip()
        blocks.append(
            f"[Document {idx} | ID: {doc_id} | Level: {doc_level} | Type: {doc_type}]\n{body}"
        )
    return "\n\n".join(blocks)


def extract_k2_retrieved_pairs(
    docs: Sequence[Mapping[str, Any]],
) -> tuple[tuple[str, str], ...]:
    """Extract deduplicated canonical `(rxcui_a, rxcui_b)` pairs from `K2` DDI document metadata."""
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[str, str]] = []
    for doc in docs:
        raw_meta = doc.get("metadata")
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        doc_type = str(doc.get("doc_type") or meta.get("doc_type") or "DDI").upper()
        if doc_type != "DDI":
            continue
        rxcuis = meta.get("resolved_rxcuis") or doc.get("resolved_rxcuis") or ()
        if (
            isinstance(rxcuis, Sequence)
            and not isinstance(rxcuis, (str, bytes))
            and len(rxcuis) >= 2
            and rxcuis[0] is not None
            and rxcuis[1] is not None
        ):
            a, b = str(rxcuis[0]).strip(), str(rxcuis[1]).strip()
            if a and b and a.lower() != "none" and b.lower() != "none" and a != b:
                pair = (a, b) if a < b else (b, a)
                if pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)
    return tuple(pairs)


def parse_hybrid_trace_payload(
    payload: Mapping[str, Any],
    *,
    k2_doc_lookup: Mapping[str, Mapping[str, Any]] | None = None,
) -> RetrievalResult:
    """Normalize a `ddi-rag` retrieval payload (`RetrievalTraceResult` or `preds/*.jsonl` row)."""
    if "context_text" in payload and "retrieved_pairs" in payload:
        return RetrievalResult.from_dict(payload)

    raw_docs: Sequence[Mapping[str, Any]] = (
        payload.get("reranked_documents")
        or payload.get("retrieved_docs")
        or payload.get("documents")
        or ()
    )

    hydrated_docs: list[dict[str, Any]] = []
    for raw_doc in raw_docs:
        doc_copy = dict(raw_doc)
        doc_id = str(doc_copy.get("doc_id", "")).strip()
        if (not doc_copy.get("text") or "metadata" not in doc_copy) and k2_doc_lookup and doc_id in k2_doc_lookup:
            corpus_doc = k2_doc_lookup[doc_id]
            doc_copy.setdefault("text", corpus_doc.get("text", ""))
            doc_copy.setdefault("doc_type", corpus_doc.get("doc_type", "DDI"))
            corpus_meta = corpus_doc.get("metadata") or {}
            doc_copy.setdefault("doc_level", corpus_meta.get("doc_level", "D0"))
            doc_copy.setdefault("metadata", corpus_meta)
        hydrated_docs.append(doc_copy)

    context_text = str(
        payload.get("context_text") or format_k2_documents_for_context(hydrated_docs)
    )
    retrieved_pairs = extract_k2_retrieved_pairs(hydrated_docs)

    stage_timings = payload.get("stage_timings_ms")
    latency_ms = float(
        payload.get("total_latency_ms")
        or payload.get("retrieval_latency_ms")
        or payload.get("latency_ms")
        or (
            float(stage_timings.get("retrieval", 0.0)) * 1000.0
            if isinstance(stage_timings, Mapping)
            and float(stage_timings.get("retrieval", 0.0)) < 50.0
            else (
                float(stage_timings.get("retrieval", 0.0))
                if isinstance(stage_timings, Mapping)
                else 0.0
            )
        )
    )

    raw_metadata: dict[str, Any] = {
        "doc_ids": [str(d.get("doc_id", "")) for d in hydrated_docs],
        "scores": [d.get("score") for d in hydrated_docs],
        "retrieval_sources": [d.get("retrieval_sources", []) for d in hydrated_docs],
    }
    if isinstance(stage_timings, Mapping):
        raw_metadata["stage_timings_ms"] = dict(stage_timings)
    if "trace" in payload and isinstance(payload["trace"], Mapping):
        raw_metadata["trace"] = dict(payload["trace"])

    return RetrievalResult(
        context_text=context_text,
        retrieved_pairs=retrieved_pairs,
        retrieval_latency_ms=latency_ms,
        raw_metadata=raw_metadata,
    )


def run_hybrid_batch_retrieval(
    *,
    benchmark_path: Path,
    output_path: Path,
    repo_dir: Path,
    knowledge_level: str = "K2",
    dense_top_k: int = 5,
    bm25_top_k: int = 5,
    rerank_top_n: int = 3,
    limit: int | None = None,
    allow_mock: bool = False,
    timeout_seconds: float | None = None,
) -> Path:
    """Execute zero-cold-start batch retrieval inside `../ddi-rag`'s `uv` environment."""
    cfg_payload = json.dumps(
        {
            "benchmark_path": str(benchmark_path.resolve()),
            "output_path": str(output_path.resolve()),
            "knowledge_level": knowledge_level.upper(),
            "dense_top_k": dense_top_k,
            "bm25_top_k": bm25_top_k,
            "rerank_top_n": rerank_top_n,
            "limit": limit,
            "allow_mock": allow_mock,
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
            _INLINE_DDI_RAG_BATCH_SCRIPT,
            cfg_payload,
        ],
        check=True,
        timeout=timeout_seconds,
    )
    return output_path


class HybridK2Adapter:
    """Retrieval adapter for `ddi-rag` supporting `K2 (5, 3)` and `K2 (8, 6)`."""

    def __init__(
        self,
        *,
        system_name: str,
        dense_top_k: int,
        bm25_top_k: int,
        rerank_top_n: int,
        config: AdapterConfig | None = None,
        mode: AdapterMode | None = None,
        cache_path: Path | None = None,
        allow_mock: bool = False,
    ) -> None:
        self.system_name = system_name
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rerank_top_n = rerank_top_n
        self.config = config or AdapterConfig()
        self.mode: AdapterMode = mode or self.config.hybrid_mode
        self.cache_path = cache_path
        self.allow_mock = allow_mock

        self._k2_docs_by_id: dict[str, dict[str, Any]] | None = None
        self._cache_by_query_id: dict[str, RetrievalResult] = {}
        self._cache_by_group_id: dict[str, RetrievalResult] = {}
        self._cache_by_query_text: dict[str, RetrievalResult] = {}
        self._cache_loaded = False

    @classmethod
    def k2_best_value(
        cls,
        config: AdapterConfig | None = None,
        *,
        cache_path: Path | None = None,
        mode: AdapterMode | None = None,
    ) -> HybridK2Adapter:
        """Primary efficiency baseline: `Hybrid K2 (top_k=5, top_n=3)`."""
        cfg = config or AdapterConfig()
        return cls(
            system_name="hybrid_k2_5_3",
            dense_top_k=5,
            bm25_top_k=5,
            rerank_top_n=3,
            config=cfg,
            mode=mode,
            cache_path=cache_path or cfg.hybrid_cache_5_3_path,
        )

    @classmethod
    def k2_clinical_safety(
        cls,
        config: AdapterConfig | None = None,
        *,
        cache_path: Path | None = None,
        mode: AdapterMode | None = None,
    ) -> HybridK2Adapter:
        """Mandatory clinical-safety baseline: `Hybrid K2 (top_k=8, top_n=6)`."""
        cfg = config or AdapterConfig()
        return cls(
            system_name="hybrid_k2_8_6",
            dense_top_k=8,
            bm25_top_k=8,
            rerank_top_n=6,
            config=cfg,
            mode=mode,
            cache_path=cache_path or cfg.hybrid_cache_8_6_path,
        )

    def _ensure_k2_corpus_loaded(self) -> dict[str, dict[str, Any]]:
        if self._k2_docs_by_id is None:
            lookup: dict[str, dict[str, Any]] = {}
            docs_path = self.config.hybrid_k2_docs_path
            if not docs_path.is_file():
                alt_path = self.config.hybrid_repo_dir / "output" / "K2" / "documents.jsonl"
                if alt_path.is_file():
                    docs_path = alt_path
            if docs_path.is_file():
                with docs_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        doc_id = str(row.get("doc_id", "")).strip()
                        if doc_id:
                            lookup[doc_id] = row
            self._k2_docs_by_id = lookup
        return self._k2_docs_by_id

    def _ensure_cache_loaded(self) -> None:
        if self._cache_loaded:
            return
        if self.cache_path is None or not self.cache_path.is_file():
            raise FileNotFoundError(
                f"HybridK2Adapter ({self.system_name}) in 'jsonl' mode requires an existing "
                f"cache_path, got: {self.cache_path}"
            )

        raw_rows: list[dict[str, Any]] = []
        needs_corpus_hydration = False
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                raw_rows.append(row)
                docs = (
                    row.get("reranked_documents")
                    or row.get("retrieved_docs")
                    or row.get("documents")
                    or ()
                )
                for d in docs:
                    if not d.get("text") or "metadata" not in d:
                        needs_corpus_hydration = True
                        break

        k2_lookup = self._ensure_k2_corpus_loaded() if needs_corpus_hydration else None
        for row in raw_rows:
            result = parse_hybrid_trace_payload(row, k2_doc_lookup=k2_lookup)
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
        """Retrieve `K2` grounding context and normalized pairs via `jsonl`, `cli`, or `http`."""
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
                f"Query not found in Hybrid JSONL cache ({self.cache_path}): "
                f"query_id={query_id!r}, base_group_id={base_group_id!r}, query={q_clean!r}"
            )

        if self.mode == "http":
            if not self.config.hybrid_base_url:
                raise ValueError(
                    f"{self.system_name}: HYBRID_RAG_BASE_URL is required when mode='http'."
                )
            t0 = time.perf_counter()
            resp = httpx.post(
                self.config.hybrid_base_url,
                json={
                    "query": query,
                    "knowledge_level": self.config.hybrid_knowledge_level,
                    "dense_top_k": self.dense_top_k,
                    "bm25_top_k": self.bm25_top_k,
                    "rerank_top_n": self.rerank_top_n,
                },
                timeout=self.config.timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
            payload.setdefault("total_latency_ms", (time.perf_counter() - t0) * 1000.0)
            return parse_hybrid_trace_payload(
                payload, k2_doc_lookup=self._ensure_k2_corpus_loaded()
            )

        # CLI subprocess mode
        req_json = json.dumps(
            {
                "query": query,
                "knowledge_level": self.config.hybrid_knowledge_level,
                "dense_top_k": self.dense_top_k,
                "bm25_top_k": self.bm25_top_k,
                "rerank_top_n": self.rerank_top_n,
                "allow_mock": self.allow_mock,
            }
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "uv",
                "--directory",
                str(self.config.hybrid_repo_dir.resolve()),
                "run",
                "python",
                "-c",
                _INLINE_DDI_RAG_SINGLE_SCRIPT,
                req_json,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=self.config.timeout_seconds,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        payload = json.loads(lines[-1])
        if not payload.get("total_latency_ms"):
            payload["total_latency_ms"] = elapsed_ms
        return parse_hybrid_trace_payload(payload)
