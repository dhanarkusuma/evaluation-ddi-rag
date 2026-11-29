from __future__ import annotations

from evaluation_ddi_rag.runners.base import (
    BaseRAGAdapter,
    JudgeOutput,
    LLMInteractionItem,
    LLMOutput,
    PairStatus,
    QARunOutput,
    RetrievalResult,
    RunTelemetry,
    decode_pair_key,
    encode_pair_key,
)
from evaluation_ddi_rag.runners.checkpoint import JSONLCheckpoint
from evaluation_ddi_rag.runners.generator import SharedLLMGenerator
from evaluation_ddi_rag.runners.hybrid_adapter import (
    HybridK2Adapter,
    extract_k2_retrieved_pairs,
    format_k2_documents_for_context,
    parse_hybrid_trace_payload,
    run_hybrid_batch_retrieval,
)
from evaluation_ddi_rag.runners.kg_adapter import (
    KGDDIAdapter,
    parse_kg_traversal_payload,
    run_kg_batch_retrieval,
)
from evaluation_ddi_rag.runners.norag_adapter import NoRAGAdapter
from evaluation_ddi_rag.runners.prompts import (
    JUDGE_SYSTEM_PROMPT,
    JUDGE_USER_PROMPT_TEMPLATE,
    QA_SYSTEM_PROMPT,
    QA_USER_PROMPT_TEMPLATE,
    build_judge_messages,
    build_qa_messages,
)
from evaluation_ddi_rag.runners.rate_limiter import (
    TokenRateLimiter,
    compute_backoff_seconds,
    estimate_message_tokens,
    is_rate_limit_error,
    parse_retry_after_seconds,
)

__all__ = [
    "JUDGE_SYSTEM_PROMPT",
    "JUDGE_USER_PROMPT_TEMPLATE",
    "QA_SYSTEM_PROMPT",
    "QA_USER_PROMPT_TEMPLATE",
    "BaseRAGAdapter",
    "HybridK2Adapter",
    "JSONLCheckpoint",
    "JudgeOutput",
    "KGDDIAdapter",
    "LLMInteractionItem",
    "LLMOutput",
    "NoRAGAdapter",
    "PairStatus",
    "QARunOutput",
    "RetrievalResult",
    "RunTelemetry",
    "SharedLLMGenerator",
    "TokenRateLimiter",
    "build_judge_messages",
    "build_qa_messages",
    "compute_backoff_seconds",
    "decode_pair_key",
    "encode_pair_key",
    "estimate_message_tokens",
    "extract_k2_retrieved_pairs",
    "format_k2_documents_for_context",
    "is_rate_limit_error",
    "parse_hybrid_trace_payload",
    "parse_kg_traversal_payload",
    "parse_retry_after_seconds",
    "run_hybrid_batch_retrieval",
    "run_kg_batch_retrieval",
]
