from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evaluation_ddi_rag.cli import build_parser
from evaluation_ddi_rag.config import (
    JudgeConfig,
    QAConfig,
    is_anthropic_claude_model,
    is_claude_adaptive_thinking_model,
)
from evaluation_ddi_rag.evaluators import LLMJudge
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder import QABenchmarkItem, write_qa_benchmark
from evaluation_ddi_rag.runners import (
    JSONLCheckpoint,
    JudgeOutput,
    LLMOutput,
    QARunOutput,
    SharedLLMGenerator,
    build_strict_json_schema,
    extract_json_object,
    is_non_retryable_api_error,
    is_transient_provider_error,
    is_unsupported_response_format_error,
)


def _sample_item_and_run() -> tuple[QABenchmarkItem, QARunOutput]:
    item = QABenchmarkItem(
        query_id="q_0001",
        base_group_id="bg_0001",
        sampling_type="one_interaction",
        topology="pair",
        is_negative=False,
        user_query="Can warfarin and aspirin be taken together?",
        entities=(
            EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
            EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
        ),
        ground_truth_interactions=(),
    )
    run_out = QARunOutput(
        query_id="q_0001",
        system_name="kg_ddi",
        retrieved_context="Interactions:\n(aspirin, warfarin, Major, DDInter 2.0)",
        llm_output=LLMOutput(
            has_interaction=True,
            interactions=[],
            answer="Aspirin and warfarin have a documented Major interaction.",
        ),
    )
    return item, run_out


def test_openrouter_config_precedence_and_claude_5_5_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert is_claude_adaptive_thinking_model("anthropic/claude-sonnet-5.5") is True
    assert is_claude_adaptive_thinking_model("anthropic/claude-sonnet-5.5:batch") is True
    assert is_claude_adaptive_thinking_model("anthropic/claude-opus-5") is True
    assert is_claude_adaptive_thinking_model("~anthropic/claude-sonnet-latest") is True
    assert is_claude_adaptive_thinking_model("anthropic/claude-sonnet-4.6") is False
    assert is_claude_adaptive_thinking_model("anthropic/claude-sonnet-4.5") is False
    assert is_claude_adaptive_thinking_model("openai/gpt-4o") is False

    assert is_anthropic_claude_model("anthropic/claude-sonnet-4.5") is True
    assert is_anthropic_claude_model("openai/gpt-4o") is False

    # 1. Verify strict OPENROUTER_API_KEY resolution (must not pick OPENAI_API_KEY)
    env_file = tmp_path / "openrouter.env"
    env_file.write_text(
        "OPENAI_API_KEY=sk-openai-should-not-leak\n"
        "GEMINI_API_KEY=gem-should-not-leak\n"
        "OPENROUTER_API_KEY=sk-or-v1-secret\n"
        "OPENROUTER_SITE_URL=https://ddi-eval.local\n"
        "OPENROUTER_PROVIDER_ORDER=Anthropic,Amazon Bedrock\n"
        "OPENROUTER_ALLOW_FALLBACKS=true\n"
        "JUDGE_PROVIDER=openrouter\n"
        "JUDGE_MODEL=anthropic/claude-sonnet-5.5\n",
        encoding="utf-8",
    )
    cfg = JudgeConfig.from_env(env_path=env_file, base_dir=tmp_path)
    assert cfg.provider == "openrouter"
    assert cfg.model == "anthropic/claude-sonnet-5.5"
    assert cfg.api_key == "sk-or-v1-secret"
    assert cfg.base_url == "https://openrouter.ai/api/v1"
    assert cfg.max_tokens == 2048
    assert cfg.reasoning_effort == "low"
    assert cfg.json_mode == "auto"
    assert cfg.openrouter_app_name == "evaluation-ddi-rag"
    assert cfg.openrouter_site_url == "https://ddi-eval.local"
    assert cfg.openrouter_provider_order == ("Anthropic", "Amazon Bedrock")
    assert cfg.openrouter_allow_fallbacks is True

    # 2. Verify missing OPENROUTER_API_KEY does NOT leak OPENAI_API_KEY and fails cleanly on client init
    env_missing_or = tmp_path / "missing_or.env"
    env_missing_or.write_text(
        "OPENAI_API_KEY=sk-openai-only\n"
        "JUDGE_PROVIDER=openrouter\n"
        "JUDGE_MODEL=anthropic/claude-sonnet-5.5\n",
        encoding="utf-8",
    )
    cfg_missing = JudgeConfig.from_env(env_path=env_missing_or, base_dir=tmp_path)
    assert cfg_missing.api_key == ""
    judge_missing = LLMJudge(cfg_missing)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        judge_missing._get_openai_client()

    # 3. Verify CLI provider_override + model_override on a Gemini default .env still resolves OpenRouter key & 5.5 defaults
    env_gemini_default = tmp_path / "gem_default.env"
    env_gemini_default.write_text(
        "JUDGE_PROVIDER=gemini\n"
        "JUDGE_MODEL=gemini-2.5-pro\n"
        "OPENROUTER_API_KEY=sk-or-override-ok\n",
        encoding="utf-8",
    )
    cfg_override = JudgeConfig.from_env(
        env_path=env_gemini_default,
        base_dir=tmp_path,
        provider_override="openrouter",
        model_override="anthropic/claude-sonnet-5.5",
    )
    assert cfg_override.provider == "openrouter"
    assert cfg_override.api_key == "sk-or-override-ok"
    assert cfg_override.base_url == "https://openrouter.ai/api/v1"
    assert cfg_override.max_tokens == 2048
    assert cfg_override.reasoning_effort == "low"

    # 4. Non-thinking Claude 4.5 on OpenRouter defaults to max_tokens=512 & reasoning_effort=None
    cfg_c45 = JudgeConfig.from_env(
        env_path=env_gemini_default,
        base_dir=tmp_path,
        provider_override="openrouter",
        model_override="anthropic/claude-sonnet-4.5",
    )
    assert cfg_c45.max_tokens == 512
    assert cfg_c45.reasoning_effort is None


def test_extract_json_object_and_strict_json_schema() -> None:
    # 1. Clean JSON
    clean = '{"extrinsic_hallucination": 0, "json_consistency": 1, "rationale": "Grounded."}'
    assert extract_json_object(clean)["json_consistency"] == 1

    # 2. Prose preamble + markdown code fence + trailing explanation
    fenced_with_prose = (
        "Here is my clinical groundedness audit:\n\n"
        "```json\n"
        '{\n  "extrinsic_hallucination": 1,\n  "json_consistency": 0,\n'
        '  "rationale": "Fabricated {CYP3A4} mechanism not in context."\n}\n'
        "```\n"
        "Let me know if further details are needed."
    )
    parsed_fenced = extract_json_object(fenced_with_prose)
    assert parsed_fenced["extrinsic_hallucination"] == 1
    assert "{CYP3A4}" in parsed_fenced["rationale"]

    # 3. Unfenced inline JSON embedded inside prose
    inline_prose = (
        'Audit complete -> {"extrinsic_hallucination": 0, "json_consistency": 1, '
        '"rationale": "Matches context."} (end)'
    )
    assert extract_json_object(inline_prose)["rationale"] == "Matches context."

    # 4. Invalid / empty inputs raise ValueError
    with pytest.raises(ValueError, match="Empty"):
        extract_json_object("   ")
    with pytest.raises(ValueError, match="Could not extract"):
        extract_json_object("No JSON object anywhere in this text [1, 2, 3].")

    # 5. Strict JSON schema enforces additionalProperties=False and full required lists recursively
    judge_rf = build_strict_json_schema("judge_verdict", JudgeOutput.model_json_schema())
    assert judge_rf["type"] == "json_schema"
    assert judge_rf["json_schema"]["strict"] is True
    j_schema = judge_rf["json_schema"]["schema"]
    assert j_schema["additionalProperties"] is False
    assert set(j_schema["required"]) == {
        "extrinsic_hallucination",
        "json_consistency",
        "rationale",
    }

    qa_rf = build_strict_json_schema("qa_response", LLMOutput.model_json_schema())
    q_schema = qa_rf["json_schema"]["schema"]
    assert q_schema["additionalProperties"] is False
    assert set(q_schema["required"]) == {"has_interaction", "interactions", "answer"}
    item_def = q_schema["$defs"]["LLMInteractionItem"]
    assert item_def["additionalProperties"] is False
    assert set(item_def["required"]) == {
        "drug_a",
        "drug_b",
        "severity",
        "interaction_categories",
    }


def test_llm_judge_openrouter_claude_5_5_payload_and_openai_parity() -> None:
    item, run_out = _sample_item_and_run()
    captured_calls: list[dict[str, Any]] = []

    def fake_create(**kwargs: Any) -> Any:
        captured_calls.append(kwargs)
        msg = SimpleNamespace(
            content=json.dumps(
                {
                    "extrinsic_hallucination": 0,
                    "json_consistency": 1,
                    "rationale": "Strictly faithful to KG context.",
                }
            )
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(total_tokens=420),
            error=None,
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    # Case A: OpenRouter + anthropic/claude-sonnet-5.5
    judge_c55 = LLMJudge(
        JudgeConfig(
            provider="openrouter",
            model="anthropic/claude-sonnet-5.5",
            api_key="sk-or-test",
            openrouter_provider_order=("Anthropic",),
            openrouter_allow_fallbacks=True,
        )
    )
    judge_c55._openai_client = fake_client
    verdict = judge_c55.evaluate_single(item, run_out)
    assert verdict.extrinsic_hallucination == 0
    assert verdict.json_consistency == 1

    assert len(captured_calls) == 1
    c55_req = captured_calls[0]
    assert c55_req["model"] == "anthropic/claude-sonnet-5.5"
    # Claude 5.5 MUST NOT receive temperature or seed
    assert "temperature" not in c55_req
    assert "seed" not in c55_req
    assert c55_req["max_tokens"] == 2048
    assert c55_req["response_format"]["type"] == "json_schema"
    assert c55_req["response_format"]["json_schema"]["strict"] is True
    assert c55_req["extra_body"]["reasoning"] == {"effort": "low"}
    assert c55_req["extra_body"]["provider"] == {
        "order": ["Anthropic"],
        "allow_fallbacks": True,
    }

    # Case B: Native OpenAI gpt-4o preserves temperature, seed, and json_object
    captured_calls.clear()
    judge_oai = LLMJudge(
        JudgeConfig(
            provider="openai",
            model="gpt-4o",
            api_key="sk-test",
            temperature=0.0,
            seed=42,
        )
    )
    judge_oai._openai_client = fake_client
    judge_oai.evaluate_single(item, run_out)
    assert len(captured_calls) == 1
    oai_req = captured_calls[0]
    assert oai_req["temperature"] == 0.0
    assert oai_req["seed"] == 42
    assert oai_req["response_format"] == {"type": "json_object"}
    assert "extra_body" not in oai_req


def test_openrouter_400_downgrade_fatal_402_failfast_and_529_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item, run_out = _sample_item_and_run()
    sleep_calls: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

    # 1. Error taxonomy helpers
    err_402 = RuntimeError("Error code: 402 - This request requires more credits, or fewer max_tokens.")
    err_402.status_code = 402  # type: ignore[attr-defined]
    assert is_non_retryable_api_error(err_402) is True

    err_rf = RuntimeError("Error code: 400 - Provider returned error: response_format json_schema is not supported")
    err_rf.status_code = 400  # type: ignore[attr-defined]
    assert is_unsupported_response_format_error(err_rf) is True
    assert is_non_retryable_api_error(err_rf) is False

    err_529 = RuntimeError("Error code: 529 - Anthropic upstream overloaded")
    err_529.status_code = 529  # type: ignore[attr-defined]
    assert is_transient_provider_error(err_529) is True
    assert is_non_retryable_api_error(err_529) is False

    # 2. Automatic one-time downgrade on 400 response_format error -> succeeds with prose+fenced JSON
    downgrade_calls: list[dict[str, Any]] = []

    def create_with_rf_rejection(**kwargs: Any) -> Any:
        downgrade_calls.append(kwargs)
        if "response_format" in kwargs:
            raise err_rf
        msg = SimpleNamespace(
            content=(
                "Sure! Here is the JSON verdict:\n```json\n"
                '{"extrinsic_hallucination": 0, "json_consistency": 1, "rationale": "Fallback mode ok."}\n```'
            )
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(total_tokens=300),
            error=None,
        )

    judge_dg = LLMJudge(
        JudgeConfig(
            provider="openrouter",
            model="anthropic/claude-sonnet-5.5",
            api_key="sk-or-test",
        )
    )
    judge_dg._openai_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create_with_rf_rejection)
        )
    )
    verdict_dg, is_fb = judge_dg._evaluate_single_detailed(item, run_out)
    assert is_fb is False
    assert verdict_dg.rationale == "Fallback mode ok."
    assert len(downgrade_calls) == 2
    assert "response_format" in downgrade_calls[0]
    assert "response_format" not in downgrade_calls[1]
    assert len(sleep_calls) == 0

    # 3. Fatal 402 fails fast on attempt 1 with ZERO retry sleeps
    fatal_attempts = 0

    def create_402(**_kwargs: Any) -> Any:
        nonlocal fatal_attempts
        fatal_attempts += 1
        raise err_402

    judge_402 = LLMJudge(
        JudgeConfig(
            provider="openrouter",
            model="anthropic/claude-sonnet-5.5",
            api_key="sk-or-test",
            max_retries=5,
        )
    )
    judge_402._openai_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_402))
    )
    with pytest.raises(RuntimeError, match="non-retryable"):
        judge_402.evaluate_single(item, run_out)
    assert fatal_attempts == 1
    assert len(sleep_calls) == 0

    # 4. Transient 529 + empty choices retry cleanly and succeed
    transient_attempts = 0

    def create_transient(**_kwargs: Any) -> Any:
        nonlocal transient_attempts
        transient_attempts += 1
        if transient_attempts == 1:
            raise err_529
        if transient_attempts == 2:
            return SimpleNamespace(choices=[], usage=None, error=None)
        msg = SimpleNamespace(
            content='{"extrinsic_hallucination": 0, "json_consistency": 1, "rationale": "Recovered."}'
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(total_tokens=250),
            error=None,
        )

    judge_529 = LLMJudge(
        JudgeConfig(
            provider="openrouter",
            model="anthropic/claude-sonnet-5.5",
            api_key="sk-or-test",
            max_retries=4,
        )
    )
    judge_529._openai_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_transient))
    )
    verdict_rec = judge_529.evaluate_single(item, run_out)
    assert verdict_rec.rationale == "Recovered."
    assert transient_attempts == 3
    assert len(sleep_calls) == 2


def test_shared_generator_openrouter_and_cli_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    item, run_out = _sample_item_and_run()

    # 1. SharedLLMGenerator OpenRouter + Claude 5.5 transport check
    gen_calls: list[dict[str, Any]] = []

    def fake_gen_create(**kwargs: Any) -> Any:
        gen_calls.append(kwargs)
        msg = SimpleNamespace(
            content=json.dumps(
                {
                    "has_interaction": True,
                    "interactions": [
                        {
                            "drug_a": "aspirin",
                            "drug_b": "warfarin",
                            "severity": "Major",
                            "interaction_categories": ["Blood"],
                        }
                    ],
                    "answer": "Major interaction documented.",
                }
            )
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(prompt_tokens=210, completion_tokens=95),
            error=None,
        )

    gen = SharedLLMGenerator(
        QAConfig(
            provider="openrouter",
            model="anthropic/claude-sonnet-5.5",
            api_key="sk-or-gen",
        )
    )
    gen._openai_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_gen_create))
    )
    llm_out, telem, parse_err, _ = gen.generate(
        item.user_query, run_out.retrieved_context
    )
    assert parse_err is False
    assert llm_out.has_interaction is True
    assert telem.prompt_tokens == 210
    assert "temperature" not in gen_calls[0]
    assert gen_calls[0]["response_format"]["type"] == "json_schema"
    assert gen_calls[0]["extra_body"]["reasoning"] == {"effort": "low"}

    # 2. CLI judge-qa --provider openrouter --model anthropic/claude-sonnet-5.5 --dry-run --json
    bench_file = tmp_path / "bench.jsonl"
    pred_file = tmp_path / "qa_kg_ddi.jsonl"
    write_qa_benchmark([item], bench_file)
    JSONLCheckpoint(pred_file).append(run_out)

    parser = build_parser()
    capsys.readouterr()
    args = parser.parse_args(
        [
            "judge-qa",
            "--benchmark",
            str(bench_file),
            "--systems",
            f"kg_ddi={pred_file}",
            "--provider",
            "openrouter",
            "--model",
            "anthropic/claude-sonnet-5.5",
            "--reasoning-effort",
            "low",
            "--max-tokens",
            "2048",
            "--out",
            str(tmp_path / "judge_eval.jsonl"),
            "--dry-run",
            "--json",
        ]
    )
    assert args.func(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["judge_provider"] == "openrouter"
    assert payload["judge_model"] == "anthropic/claude-sonnet-5.5"
    assert payload["judge_reasoning_effort"] == "low"
    assert payload["judge_max_tokens"] == 2048
    assert payload["plan"]["pending_tasks"] == 1
