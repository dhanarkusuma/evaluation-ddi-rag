from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

AdapterMode = Literal["jsonl", "cli", "http"]
LLMProviderName = Literal[
    "openai", "openrouter", "gemini", "openai_compatible", "mock"
]
JsonResponseMode = Literal["auto", "json_object", "json_schema", "prompt_only"]
ReasoningEffort = Literal["low", "medium", "high", "xhigh", "max"]

OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_CLAUDE_ADAPTIVE_RE = re.compile(
    r"claude-(?:(?:sonnet|opus|haiku)-)?([5-9]|\d{2,})(?:\b|[.\-:])",
    re.IGNORECASE,
)


def is_anthropic_claude_model(model: str) -> bool:
    """Return True if `model` targets an Anthropic Claude model slug."""
    cleaned = model.strip().lower().lstrip("~")
    return cleaned.startswith("anthropic/") or "claude" in cleaned


def is_claude_adaptive_thinking_model(model: str) -> bool:
    """Return True if `model` is a Claude 5+ adaptive-thinking model (e.g. `anthropic/claude-sonnet-5.5`)."""
    cleaned = model.strip().lower()
    if cleaned in {
        "~anthropic/claude-sonnet-latest",
        "~anthropic/claude-opus-latest",
        "anthropic/claude-sonnet-latest",
        "anthropic/claude-opus-latest",
    }:
        return True
    return bool(_CLAUDE_ADAPTIVE_RE.search(cleaned))

DDI_CATEGORY_MAP: dict[str, str] = {
    "A": "Interaction involving alimentary tract and metabolism drugs",
    "B": "Interaction involving blood and blood forming organs drugs",
    "D": "Interaction involving dermatologicals drugs",
    "H": "Interaction involving systemic hormonal preparations, excluding sex hormones and insulins drugs",
    "L": "Interaction involving antineoplastic and immunomodulating agents drugs",
    "P": "Interaction involving antiparasitic products, insecticides and repellents drugs",
    "R": "Interaction involving respiratory system drugs",
    "V": "Interaction involving various drugs",
}


def _load_env_file(dotenv_path: Path) -> dict[str, str]:
    """Parse key=value pairs from a .env file if it exists."""
    env_vars: dict[str, str] = {}
    if not dotenv_path.is_file():
        return env_vars

    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                env_vars[k] = v
    return env_vars


def _parse_env_bool(raw: str | None, default: bool) -> bool:
    """Parse boolean environment variable string deterministically."""
    if raw is None or not raw.strip():
        return default
    cleaned = raw.strip().lower()
    if cleaned in {"true", "1", "yes", "on"}:
        return True
    if cleaned in {"false", "0", "no", "off"}:
        return False
    raise ValueError(
        f"Invalid boolean environment value {raw!r}. Expected true/false/1/0/yes/no."
    )


def _parse_optional_cap(raw: str | None, default: int | None) -> int | None:
    """Parse optional positive integer cap (`0`, negative, or `none`/`unlimited` -> `None`)."""
    if raw is None or not raw.strip():
        return default
    cleaned = raw.strip().lower()
    if cleaned in {"none", "null", "unlimited"}:
        return None
    val = int(cleaned)
    return val if val > 0 else None


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    ddi_inter_dataset: Path
    rxnorm_ingredients: Path
    rxnorm_precise_ingredient: Path
    rxnorm_ingredient_synonyms: Path
    rxnorm_precise_ingredient_synonyms: Path
    rxnorm_brand_products: Path
    only_rxnorm: bool = True
    alias_cap: int | None = 10
    product_cap: int | None = 10

    def __post_init__(self) -> None:
        """Validate existence of all configured files/directories and cap invariants."""
        paths = [
            ("DDI_INTER_DATASET", self.ddi_inter_dataset),
            ("RXNORM_INGREDIENTS", self.rxnorm_ingredients),
            ("RXNORM_PRECISE_INGREDIENT", self.rxnorm_precise_ingredient),
            ("RXNORM_INGREDIENT_SYNONYMS", self.rxnorm_ingredient_synonyms),
            (
                "RXNORM_PRECISE_INGREDIENT_SYNONYMS",
                self.rxnorm_precise_ingredient_synonyms,
            ),
            ("RXNORM_BRAND_PRODUCTS", self.rxnorm_brand_products),
        ]
        for name, path in paths:
            if not path.exists():
                raise FileNotFoundError(
                    f"Configured dataset path for '{name}' does not exist: {path.resolve()}"
                )
        if self.alias_cap is not None and self.alias_cap <= 0:
            raise ValueError(
                f"alias_cap must be a positive integer or None, got {self.alias_cap}."
            )
        if self.product_cap is not None and self.product_cap <= 0:
            raise ValueError(
                f"product_cap must be a positive integer or None, got {self.product_cap}."
            )

    @classmethod
    def from_env(
        cls, env_path: str | Path | None = ".env", base_dir: Path | None = None
    ) -> DatasetConfig:
        """Load dataset configuration from environment variables or .env file with defaults."""
        root_dir = Path(base_dir) if base_dir else Path.cwd()
        file_env: dict[str, str] = {}
        if env_path is not None:
            resolved_env_path = (
                root_dir / env_path
                if not Path(env_path).is_absolute()
                else Path(env_path)
            )
            file_env = _load_env_file(resolved_env_path)

        def _get_path(key: str, default: str) -> Path:
            raw = os.environ.get(key) or file_env.get(key) or default
            p = Path(raw)
            return p if p.is_absolute() else root_dir / p

        def _get_raw(key: str) -> str | None:
            env_val = os.environ.get(key)
            if env_val is not None and env_val.strip() != "":
                return env_val
            return file_env.get(key)

        return cls(
            ddi_inter_dataset=_get_path("DDI_INTER_DATASET", "datasets/ddinter2.0"),
            rxnorm_ingredients=_get_path(
                "RXNORM_INGREDIENTS", "datasets/rxnorm/rx_norm_ingredients.csv"
            ),
            rxnorm_precise_ingredient=_get_path(
                "RXNORM_PRECISE_INGREDIENT",
                "datasets/rxnorm/rx_norm_normalize_precise_ingredients.csv",
            ),
            rxnorm_ingredient_synonyms=_get_path(
                "RXNORM_INGREDIENT_SYNONYMS",
                "datasets/rxnorm/rx_norm_ingredient_synonyms.csv",
            ),
            rxnorm_precise_ingredient_synonyms=_get_path(
                "RXNORM_PRECISE_INGREDIENT_SYNONYMS",
                "datasets/rxnorm/rx_norm_precise_ingredients_synonyms.csv",
            ),
            rxnorm_brand_products=_get_path(
                "RXNORM_BRAND_PRODUCTS", "datasets/rxnorm/rx_norm_brand_products.csv"
            ),
            only_rxnorm=_parse_env_bool(
                _get_raw("BUILD_KNOWLEDGE_ONLY_RXNORM"), default=True
            ),
            alias_cap=_parse_optional_cap(_get_raw("ALIAS_CAP"), default=10),
            product_cap=_parse_optional_cap(_get_raw("PRODUCT_CAP"), default=10),
        )


def _resolve_env_map(
    env_path: str | Path | None = ".env", base_dir: Path | None = None
) -> tuple[Path, dict[str, str]]:
    """Resolve root directory and merged environment lookup dictionary."""
    root_dir = Path(base_dir) if base_dir else Path.cwd()
    file_env: dict[str, str] = {}
    if env_path is not None:
        resolved_env_path = (
            root_dir / env_path
            if not Path(env_path).is_absolute()
            else Path(env_path)
        )
        file_env = _load_env_file(resolved_env_path)
    return root_dir, file_env


def _get_env_str(key: str, file_env: dict[str, str], default: str = "") -> str:
    raw = os.environ.get(key)
    if raw is not None and raw != "":
        return raw
    val = file_env.get(key)
    if val is not None and val != "":
        return val
    return default


def _get_optional_path(
    key: str, file_env: dict[str, str], root_dir: Path
) -> Path | None:
    raw = _get_env_str(key, file_env, "")
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else root_dir / p


@dataclass(frozen=True, slots=True)
class AdapterConfig:
    """Decoupled integration configuration for `ddi-rag` (`K2`) and `kg-ddi-qa`."""

    hybrid_mode: AdapterMode = "jsonl"
    hybrid_repo_dir: Path = Path("../ddi-rag")
    hybrid_knowledge_level: str = "K2"
    hybrid_k2_docs_path: Path = Path("output/K2/documents.jsonl")
    hybrid_cache_5_3_path: Path | None = None
    hybrid_cache_8_6_path: Path | None = None
    hybrid_base_url: str | None = None

    kg_mode: AdapterMode = "jsonl"
    kg_repo_dir: Path = Path("../kg-ddi-qa")
    kg_cache_path: Path | None = None
    kg_base_url: str | None = None
    kg_recognition_method: str | None = None
    kg_langextract_model_id: str | None = None
    kg_langextract_api_key: str | None = None

    timeout_seconds: float = 120.0

    @classmethod
    def from_env(
        cls, env_path: str | Path | None = ".env", base_dir: Path | None = None
    ) -> AdapterConfig:
        root_dir, file_env = _resolve_env_map(env_path, base_dir)

        def _rel_path(key: str, default: str) -> Path:
            raw = _get_env_str(key, file_env, default)
            p = Path(raw)
            return p if p.is_absolute() else root_dir / p

        h_mode_raw = _get_env_str("HYBRID_RAG_MODE", file_env, "jsonl").lower()
        k_mode_raw = _get_env_str("KG_RAG_MODE", file_env, "jsonl").lower()
        valid_modes = {"jsonl", "cli", "http"}
        if h_mode_raw not in valid_modes:
            raise ValueError(
                f"Invalid HYBRID_RAG_MODE='{h_mode_raw}'. Expected one of {sorted(valid_modes)}."
            )
        if k_mode_raw not in valid_modes:
            raise ValueError(
                f"Invalid KG_RAG_MODE='{k_mode_raw}'. Expected one of {sorted(valid_modes)}."
            )

        h_mode: AdapterMode = h_mode_raw  # type: ignore[assignment]
        k_mode: AdapterMode = k_mode_raw  # type: ignore[assignment]

        return cls(
            hybrid_mode=h_mode,
            hybrid_repo_dir=_rel_path("HYBRID_RAG_REPO_DIR", "../ddi-rag"),
            hybrid_knowledge_level=_get_env_str(
                "HYBRID_RAG_KNOWLEDGE_LEVEL", file_env, "K2"
            ).upper(),
            hybrid_k2_docs_path=_rel_path(
                "HYBRID_RAG_K2_DOCS_PATH", "output/K2/documents.jsonl"
            ),
            hybrid_cache_5_3_path=_get_optional_path(
                "HYBRID_RAG_CACHE_5_3", file_env, root_dir
            ),
            hybrid_cache_8_6_path=_get_optional_path(
                "HYBRID_RAG_CACHE_8_6", file_env, root_dir
            ),
            hybrid_base_url=_get_env_str("HYBRID_RAG_BASE_URL", file_env, "") or None,
            kg_mode=k_mode,
            kg_repo_dir=_rel_path("KG_RAG_REPO_DIR", "../kg-ddi-qa"),
            kg_cache_path=_get_optional_path("KG_RAG_CACHE_PATH", file_env, root_dir),
            kg_base_url=_get_env_str("KG_RAG_BASE_URL", file_env, "") or None,
            kg_recognition_method=(
                _get_env_str("KG_QUERY_PROCESSING_RECOGNITION_METHOD", file_env, "")
                or None
            ),
            kg_langextract_model_id=(
                _get_env_str("KG_QUERY_PROCESSING_LANGEXTRACT_MODEL_ID", file_env, "")
                or None
            ),
            kg_langextract_api_key=(
                _get_env_str("KG_QUERY_PROCESSING_LANGEXTRACT_API_KEY", file_env, "")
                or _get_env_str("OPENAI_API_KEY", file_env, "")
                or _get_env_str("GEMINI_API_KEY", file_env, "")
                or None
            ),
            timeout_seconds=float(
                _get_env_str("ADAPTER_TIMEOUT_SECONDS", file_env, "120.0")
            ),
        )


def _resolve_provider_api_key(
    provider: LLMProviderName,
    primary_env_key: str,
    file_env: dict[str, str],
    base_url: str | None = None,
) -> str:
    """Resolve API key strictly scoped to `provider` without cross-provider leakage."""
    explicit = _get_env_str(primary_env_key, file_env, "")
    if explicit:
        return explicit

    if provider == "openrouter":
        return _get_env_str("OPENROUTER_API_KEY", file_env, "")
    if provider == "openai":
        return _get_env_str("OPENAI_API_KEY", file_env, "")
    if provider == "gemini":
        return _get_env_str("GEMINI_API_KEY", file_env, "")
    if provider == "openai_compatible":
        if base_url and "openrouter.ai" in base_url.lower():
            return _get_env_str(
                "OPENROUTER_API_KEY", file_env, ""
            ) or _get_env_str("OPENAI_API_KEY", file_env, "")
        return _get_env_str("OPENAI_API_KEY", file_env, "") or _get_env_str(
            "OPENROUTER_API_KEY", file_env, ""
        )
    return ""


def _parse_json_mode(raw: str, env_name: str) -> JsonResponseMode:
    cleaned = (raw.strip().lower() if raw else "") or "auto"
    valid = {"auto", "json_object", "json_schema", "prompt_only"}
    if cleaned not in valid:
        raise ValueError(
            f"Invalid {env_name}={raw!r}. Expected one of {sorted(valid)}."
        )
    return cleaned  # type: ignore[return-value]


def _parse_reasoning_effort(
    raw: str, env_name: str, default: ReasoningEffort | None = None
) -> ReasoningEffort | None:
    if not raw or not raw.strip():
        return default
    cleaned = raw.strip().lower()
    if cleaned in {"none", "null", "default", "auto"}:
        return default
    valid = {"low", "medium", "high", "xhigh", "max"}
    if cleaned not in valid:
        raise ValueError(
            f"Invalid {env_name}={raw!r}. Expected one of {sorted(valid)}."
        )
    return cleaned  # type: ignore[return-value]


def _parse_provider_order(raw: str) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True, slots=True)
class QAConfig:
    """Configuration for the locked `SharedLLMGenerator` used across all RAG arms."""

    provider: LLMProviderName = "openai"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    temperature: float = 0.0
    seed: int = 42
    max_retries: int = 3
    timeout_seconds: float = 60.0
    base_url: str | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    safety_margin: float = 0.85
    max_tokens: int | None = None
    json_mode: JsonResponseMode = "auto"
    reasoning_effort: ReasoningEffort | None = None
    openrouter_app_name: str | None = None
    openrouter_site_url: str | None = None
    openrouter_provider_order: tuple[str, ...] = ()
    openrouter_allow_fallbacks: bool | None = None

    def __post_init__(self) -> None:
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError(
                f"max_tokens must be a positive integer or None, got {self.max_tokens}."
            )

    @classmethod
    def from_env(
        cls,
        env_path: str | Path | None = ".env",
        base_dir: Path | None = None,
        *,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> QAConfig:
        _, file_env = _resolve_env_map(env_path, base_dir)
        prov_raw = (
            provider_override
            if provider_override
            else _get_env_str("GENERATOR_PROVIDER", file_env, "openai")
        ).lower()
        valid_providers = {
            "openai",
            "openrouter",
            "gemini",
            "openai_compatible",
            "mock",
        }
        if prov_raw not in valid_providers:
            raise ValueError(
                f"Invalid GENERATOR_PROVIDER='{prov_raw}'. Expected one of {sorted(valid_providers)}."
            )
        provider: LLMProviderName = prov_raw  # type: ignore[assignment]
        model_name = (
            model_override
            if model_override
            else _get_env_str("GENERATOR_MODEL", file_env, "gpt-4o-mini")
        )

        explicit_base = _get_env_str("GENERATOR_BASE_URL", file_env, "") or None
        if explicit_base is None and provider == "openrouter":
            explicit_base = _get_env_str(
                "OPENROUTER_BASE_URL", file_env, OPENROUTER_DEFAULT_BASE_URL
            )

        api_key = _resolve_provider_api_key(
            provider, "GENERATOR_API_KEY", file_env, base_url=explicit_base
        )
        tpm_raw = _get_env_str("GENERATOR_TPM_LIMIT", file_env, "")
        rpm_raw = _get_env_str("GENERATOR_RPM_LIMIT", file_env, "")

        default_max_tok: int | None = None
        if provider == "openrouter":
            default_max_tok = (
                2048 if is_claude_adaptive_thinking_model(model_name) else 1024
            )
        max_tokens = _parse_optional_cap(
            _get_env_str("GENERATOR_MAX_TOKENS", file_env, "") or None,
            default=default_max_tok,
        )

        default_effort: ReasoningEffort | None = (
            "low"
            if provider in ("openrouter", "openai_compatible")
            and is_claude_adaptive_thinking_model(model_name)
            else None
        )
        effort = _parse_reasoning_effort(
            _get_env_str("GENERATOR_REASONING_EFFORT", file_env, ""),
            "GENERATOR_REASONING_EFFORT",
            default=default_effort,
        )
        allow_fb_raw = _get_env_str("OPENROUTER_ALLOW_FALLBACKS", file_env, "")
        allow_fb = (
            _parse_env_bool(allow_fb_raw, default=True)
            if allow_fb_raw.strip()
            else None
        )

        return cls(
            provider=provider,
            model=model_name,
            api_key=api_key,
            temperature=float(_get_env_str("GENERATOR_TEMPERATURE", file_env, "0.0")),
            seed=int(_get_env_str("GENERATOR_SEED", file_env, "42")),
            max_retries=int(_get_env_str("GENERATOR_MAX_RETRIES", file_env, "3")),
            timeout_seconds=float(
                _get_env_str("GENERATOR_TIMEOUT_SECONDS", file_env, "60.0")
            ),
            base_url=explicit_base,
            tpm_limit=int(tpm_raw) if tpm_raw else None,
            rpm_limit=int(rpm_raw) if rpm_raw else None,
            safety_margin=float(
                _get_env_str("GENERATOR_SAFETY_MARGIN", file_env, "0.85")
            ),
            max_tokens=max_tokens,
            json_mode=_parse_json_mode(
                _get_env_str("GENERATOR_JSON_MODE", file_env, "auto"),
                "GENERATOR_JSON_MODE",
            ),
            reasoning_effort=effort,
            openrouter_app_name=(
                _get_env_str("OPENROUTER_APP_NAME", file_env, "evaluation-ddi-rag")
                or None
            )
            if provider == "openrouter"
            else (_get_env_str("OPENROUTER_APP_NAME", file_env, "") or None),
            openrouter_site_url=_get_env_str("OPENROUTER_SITE_URL", file_env, "")
            or None,
            openrouter_provider_order=_parse_provider_order(
                _get_env_str("OPENROUTER_PROVIDER_ORDER", file_env, "")
            ),
            openrouter_allow_fallbacks=allow_fb,
        )


@dataclass(frozen=True, slots=True)
class JudgeConfig:
    """Configuration for the blind `LLMJudge` evaluator."""

    provider: LLMProviderName = "gemini"
    model: str = "gemini-2.5-pro"
    api_key: str = ""
    temperature: float = 0.0
    seed: int = 42
    max_retries: int = 5
    timeout_seconds: float = 60.0
    base_url: str | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    safety_margin: float = 0.85
    max_tokens: int | None = None
    json_mode: JsonResponseMode = "auto"
    reasoning_effort: ReasoningEffort | None = None
    openrouter_app_name: str | None = None
    openrouter_site_url: str | None = None
    openrouter_provider_order: tuple[str, ...] = ()
    openrouter_allow_fallbacks: bool | None = None

    def __post_init__(self) -> None:
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError(
                f"max_tokens must be a positive integer or None, got {self.max_tokens}."
            )

    @classmethod
    def from_env(
        cls,
        env_path: str | Path | None = ".env",
        base_dir: Path | None = None,
        *,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> JudgeConfig:
        _, file_env = _resolve_env_map(env_path, base_dir)
        prov_raw = (
            provider_override
            if provider_override
            else _get_env_str("JUDGE_PROVIDER", file_env, "gemini")
        ).lower()
        valid_providers = {
            "openai",
            "openrouter",
            "gemini",
            "openai_compatible",
            "mock",
        }
        if prov_raw not in valid_providers:
            raise ValueError(
                f"Invalid JUDGE_PROVIDER='{prov_raw}'. Expected one of {sorted(valid_providers)}."
            )
        provider: LLMProviderName = prov_raw  # type: ignore[assignment]
        model_name = (
            model_override
            if model_override
            else _get_env_str("JUDGE_MODEL", file_env, "gemini-2.5-pro")
        )

        explicit_base = _get_env_str("JUDGE_BASE_URL", file_env, "") or None
        if explicit_base is None and provider == "openrouter":
            explicit_base = _get_env_str(
                "OPENROUTER_BASE_URL", file_env, OPENROUTER_DEFAULT_BASE_URL
            )

        api_key = _resolve_provider_api_key(
            provider, "JUDGE_API_KEY", file_env, base_url=explicit_base
        )
        tpm_raw = _get_env_str("JUDGE_TPM_LIMIT", file_env, "")
        rpm_raw = _get_env_str("JUDGE_RPM_LIMIT", file_env, "")
        default_tpm: int | None = None
        if (
            not tpm_raw
            and provider == "openai"
            and model_name.startswith("gpt-4o")
            and "mini" not in model_name
        ):
            default_tpm = 450_000

        default_max_tok: int | None = None
        if provider == "openrouter":
            default_max_tok = (
                2048 if is_claude_adaptive_thinking_model(model_name) else 512
            )
        max_tokens = _parse_optional_cap(
            _get_env_str("JUDGE_MAX_TOKENS", file_env, "") or None,
            default=default_max_tok,
        )

        default_effort: ReasoningEffort | None = (
            "low"
            if provider in ("openrouter", "openai_compatible")
            and is_claude_adaptive_thinking_model(model_name)
            else None
        )
        effort = _parse_reasoning_effort(
            _get_env_str("JUDGE_REASONING_EFFORT", file_env, ""),
            "JUDGE_REASONING_EFFORT",
            default=default_effort,
        )
        allow_fb_raw = _get_env_str("OPENROUTER_ALLOW_FALLBACKS", file_env, "")
        allow_fb = (
            _parse_env_bool(allow_fb_raw, default=True)
            if allow_fb_raw.strip()
            else None
        )

        default_timeout = "90.0" if provider == "openrouter" else "60.0"

        return cls(
            provider=provider,
            model=model_name,
            api_key=api_key,
            temperature=float(_get_env_str("JUDGE_TEMPERATURE", file_env, "0.0")),
            seed=int(_get_env_str("JUDGE_SEED", file_env, "42")),
            max_retries=int(_get_env_str("JUDGE_MAX_RETRIES", file_env, "5")),
            timeout_seconds=float(
                _get_env_str("JUDGE_TIMEOUT_SECONDS", file_env, default_timeout)
            ),
            base_url=explicit_base,
            tpm_limit=int(tpm_raw) if tpm_raw else default_tpm,
            rpm_limit=int(rpm_raw) if rpm_raw else None,
            safety_margin=float(_get_env_str("JUDGE_SAFETY_MARGIN", file_env, "0.85")),
            max_tokens=max_tokens,
            json_mode=_parse_json_mode(
                _get_env_str("JUDGE_JSON_MODE", file_env, "auto"),
                "JUDGE_JSON_MODE",
            ),
            reasoning_effort=effort,
            openrouter_app_name=(
                _get_env_str("OPENROUTER_APP_NAME", file_env, "evaluation-ddi-rag")
                or None
            )
            if provider == "openrouter"
            else (_get_env_str("OPENROUTER_APP_NAME", file_env, "") or None),
            openrouter_site_url=_get_env_str("OPENROUTER_SITE_URL", file_env, "")
            or None,
            openrouter_provider_order=_parse_provider_order(
                _get_env_str("OPENROUTER_PROVIDER_ORDER", file_env, "")
            ),
            openrouter_allow_fallbacks=allow_fb,
        )
