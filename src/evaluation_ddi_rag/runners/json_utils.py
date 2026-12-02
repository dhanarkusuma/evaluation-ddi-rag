from __future__ import annotations

import copy
import json
import os
import re
from collections.abc import Mapping
from typing import Any

from evaluation_ddi_rag.config import (
     JsonResponseMode,
    LLMProviderName,
    ReasoningEffort,
    is_anthropic_claude_model,
    is_claude_adaptive_thinking_model,
)

_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*(.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Resiliently extract a JSON dictionary from raw, fenced, or prose-wrapped LLM text."""
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Empty LLM response text.")

    # Stage 1: Fast-path direct JSON object parse
    try:
        direct = json.loads(stripped)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    # Stage 2: Extract from ```json ... ``` or ``` ... ``` markdown code fences
    for match in _FENCED_JSON_RE.finditer(raw_text):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Stage 3: Balanced JSON object forward scan via JSONDecoder.raw_decode
    decoder = json.JSONDecoder()
    search_pos = 0
    while True:
        brace_idx = raw_text.find("{", search_pos)
        if brace_idx == -1:
            break
        try:
            obj, _ = decoder.raw_decode(raw_text, brace_idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        search_pos = brace_idx + 1

    raise ValueError(
        f"Could not extract a valid JSON object from response: {stripped[:200]!r}"
    )


def _enforce_strict_object_nodes(node: Any) -> Any:
    """Recursively enforce `additionalProperties: false` and full `required` lists on JSON Schema objects."""
    if isinstance(node, dict):
        out = {
            k: _enforce_strict_object_nodes(v)
            for k, v in node.items()
            if k != "default"
        }
        props = out.get("properties")
        if out.get("type") == "object" or isinstance(props, dict):
            out["type"] = "object"
            out["additionalProperties"] = False
            if isinstance(props, dict):
                out["required"] = list(props.keys())
        return out
    if isinstance(node, list):
        return [_enforce_strict_object_nodes(item) for item in node]
    return node


def build_strict_json_schema(
    name: str,
    pydantic_schema: Mapping[str, Any],
) -> dict[str, Any]:
    """Wrap a Pydantic JSON schema into an OpenRouter / Anthropic / OpenAI strict `json_schema` response_format."""
    copied = copy.deepcopy(dict(pydantic_schema))
    strict_schema = _enforce_strict_object_nodes(copied)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": strict_schema,
        },
    }


def build_openrouter_headers(
    *,
    app_name: str | None = None,
    site_url: str | None = None,
) -> dict[str, str]:
    """Build OpenRouter attribution headers (`X-Title`, `HTTP-Referer`)."""
    headers: dict[str, str] = {}
    resolved_app = (
        app_name
        or os.environ.get("OPENROUTER_APP_NAME", "").strip()
        or "evaluation-ddi-rag"
    )
    resolved_site = (
        site_url or os.environ.get("OPENROUTER_SITE_URL", "").strip()
    )
    if resolved_app:
        headers["X-Title"] = resolved_app
    if resolved_site:
        headers["HTTP-Referer"] = resolved_site
    return headers


def build_openai_chat_kwargs(
    *,
    provider: LLMProviderName,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    max_tokens: int | None,
    json_mode: JsonResponseMode,
    reasoning_effort: ReasoningEffort | None,
    openrouter_provider_order: tuple[str, ...],
    openrouter_allow_fallbacks: bool | None,
    schema_name: str,
    pydantic_schema: Mapping[str, Any],
    default_openrouter_max_tokens: int,
    force_prompt_only: bool = False,
) -> dict[str, Any]:
    """Construct model-aware `chat.completions.create` kwargs for OpenAI & OpenRouter (incl. Claude 5.5)."""
    is_adaptive_claude = is_claude_adaptive_thinking_model(model)
    is_any_claude = is_anthropic_claude_model(model)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }

    # 1. Sampling parameters: Claude 5.x adaptive-thinking rejects non-default temperature/top_p/seed
    if not is_adaptive_claude:
        kwargs["temperature"] = temperature
        if not is_any_claude:
            kwargs["seed"] = seed

    # 2. Output token cap: prevent OpenRouter 128k credit pre-authorization (HTTP 402) & thinking truncation
    effective_max_tokens = max_tokens
    if effective_max_tokens is None and provider == "openrouter":
        effective_max_tokens = (
            2048 if is_adaptive_claude else default_openrouter_max_tokens
        )
    if effective_max_tokens is not None:
        kwargs["max_tokens"] = effective_max_tokens

    # 3. Structured output mode negotiation
    if force_prompt_only or json_mode == "prompt_only":
        eff_json_mode: str = "prompt_only"
    elif json_mode in ("json_object", "json_schema"):
        eff_json_mode = json_mode
    elif is_adaptive_claude:
        eff_json_mode = "json_schema"
    elif is_any_claude:
        eff_json_mode = "prompt_only"
    else:
        eff_json_mode = "json_object"

    if eff_json_mode == "json_object":
        kwargs["response_format"] = {"type": "json_object"}
    elif eff_json_mode == "json_schema":
        kwargs["response_format"] = build_strict_json_schema(
            schema_name, pydantic_schema
        )

    # 4. OpenRouter extra_body: adaptive reasoning effort + optional provider routing
    extra_body: dict[str, Any] = {}
    eff_effort: ReasoningEffort | None = reasoning_effort
    if (
        eff_effort is None
        and is_adaptive_claude
        and provider in ("openrouter", "openai_compatible")
    ):
        eff_effort = "low"
    if eff_effort is not None:
        extra_body["reasoning"] = {"effort": eff_effort}

    provider_routing: dict[str, Any] = {}
    if openrouter_provider_order:
        provider_routing["order"] = list(openrouter_provider_order)
    if openrouter_allow_fallbacks is not None:
        provider_routing["allow_fallbacks"] = openrouter_allow_fallbacks
    if provider_routing:
        extra_body["provider"] = provider_routing

    if extra_body:
        kwargs["extra_body"] = extra_body

    return kwargs
