from __future__ import annotations

from evaluation_ddi_rag.runners.base import BaseRAGAdapter, RetrievalResult


class NoRAGAdapter(BaseRAGAdapter):
    """Closed-book baseline adapter providing empty context for control ablations."""

    def __init__(self, system_name: str = "no_rag") -> None:
        self.system_name = system_name

    def retrieve(self, query: str) -> RetrievalResult:
        """Return empty context text and zero retrieved pairs instantly."""
        return RetrievalResult(
            context_text="",
            retrieved_pairs=(),
            retrieval_latency_ms=0.0,
            linked_rxcuis=(),
            unresolved_mentions=(),
            pairwise_statuses={},
            raw_metadata={"adapter": self.system_name, "mode": "closed_book"},
        )
