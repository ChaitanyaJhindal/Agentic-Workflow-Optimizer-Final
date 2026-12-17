"""
Base contracts, request/response models, pricing catalog, and provider factory.
Zero dependencies on CrewAI, LangGraph, or LiteLLM.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from awo.config import AWOSettings


class ProviderError(RuntimeError):
    """Base error raised by AWO LLM providers."""


class ProviderExhaustedError(ProviderError):
    """Raised when every available slot or retry attempt fails."""


class OpenRouterConfigError(ProviderError):
    """Raised when OpenRouter is selected without a valid OPENROUTER_API_KEY."""


class GeminiConfigError(ProviderError):
    """Raised when Gemini is selected without a valid GEMINI_API_KEY."""


class ModelPricing(BaseModel):
    provider: Literal["groq", "openrouter", "gemini"]
    model_id: str
    context_window: int
    max_output_tokens: int
    input_price_per_million_usd: float
    output_price_per_million_usd: float
    reasoning_tier: Literal["heavy", "medium", "light"] = "medium"
    supports_tools: bool = True
    supports_prefix_cache: bool = True
    actively_hosted: bool = True


MODEL_PRICING_CATALOG: Dict[str, ModelPricing] = {
    # Groq production & reasoning models
    "openai/gpt-oss-120b": ModelPricing(
        provider="groq",
        model_id="openai/gpt-oss-120b",
        context_window=131072,
        max_output_tokens=32768,
        input_price_per_million_usd=0.15,
        output_price_per_million_usd=0.60,
        reasoning_tier="heavy",
    ),
    "openai/gpt-oss-20b": ModelPricing(
        provider="groq",
        model_id="openai/gpt-oss-20b",
        context_window=131072,
        max_output_tokens=32768,
        input_price_per_million_usd=0.075,
        output_price_per_million_usd=0.30,
        reasoning_tier="light",
    ),
    "llama-3.3-70b-versatile": ModelPricing(
        provider="groq",
        model_id="llama-3.3-70b-versatile",
        context_window=131072,
        max_output_tokens=32768,
        input_price_per_million_usd=0.59,
        output_price_per_million_usd=0.79,
        reasoning_tier="heavy",
        actively_hosted=False,
    ),
    "llama-3.1-8b-instant": ModelPricing(
        provider="groq",
        model_id="llama-3.1-8b-instant",
        context_window=131072,
        max_output_tokens=8192,
        input_price_per_million_usd=0.05,
        output_price_per_million_usd=0.08,
        reasoning_tier="light",
        actively_hosted=False,
    ),
    "qwen/qwen3-32b": ModelPricing(
        provider="groq",
        model_id="qwen/qwen3-32b",
        context_window=131072,
        max_output_tokens=16384,
        input_price_per_million_usd=0.29,
        output_price_per_million_usd=0.59,
        reasoning_tier="medium",
    ),
    "moonshotai/kimi-k2-instruct": ModelPricing(
        provider="groq",
        model_id="moonshotai/kimi-k2-instruct",
        context_window=131072,
        max_output_tokens=16384,
        input_price_per_million_usd=1.00,
        output_price_per_million_usd=3.00,
        reasoning_tier="heavy",
    ),
    # OpenRouter models (ready for config-driven switch)
    "openai/gpt-4o": ModelPricing(
        provider="openrouter",
        model_id="openai/gpt-4o",
        context_window=128000,
        max_output_tokens=16384,
        input_price_per_million_usd=2.50,
        output_price_per_million_usd=10.00,
        reasoning_tier="heavy",
    ),
    "openai/gpt-4o-mini": ModelPricing(
        provider="openrouter",
        model_id="openai/gpt-4o-mini",
        context_window=128000,
        max_output_tokens=16384,
        input_price_per_million_usd=0.15,
        output_price_per_million_usd=0.60,
        reasoning_tier="light",
    ),
    "anthropic/claude-3.5-haiku": ModelPricing(
        provider="openrouter",
        model_id="anthropic/claude-3.5-haiku",
        context_window=200000,
        max_output_tokens=8192,
        input_price_per_million_usd=0.80,
        output_price_per_million_usd=4.00,
        reasoning_tier="light",
    ),
    "anthropic/claude-3.7-sonnet": ModelPricing(
        provider="openrouter",
        model_id="anthropic/claude-3.7-sonnet",
        context_window=200000,
        max_output_tokens=16384,
        input_price_per_million_usd=3.00,
        output_price_per_million_usd=15.00,
        reasoning_tier="heavy",
    ),
    "google/gemini-2.5-flash": ModelPricing(
        provider="openrouter",
        model_id="google/gemini-2.5-flash",
        context_window=1048576,
        max_output_tokens=65536,
        input_price_per_million_usd=0.15,
        output_price_per_million_usd=0.60,
        reasoning_tier="medium",
    ),
    "deepseek/deepseek-chat-v3-0324": ModelPricing(
        provider="openrouter",
        model_id="deepseek/deepseek-chat-v3-0324",
        context_window=131072,
        max_output_tokens=16384,
        input_price_per_million_usd=0.27,
        output_price_per_million_usd=1.10,
        reasoning_tier="medium",
    ),
    "openai/gpt-4.1-nano": ModelPricing(
        provider="openrouter",
        model_id="openai/gpt-4.1-nano",
        context_window=1047576,
        max_output_tokens=32768,
        input_price_per_million_usd=0.10,
        output_price_per_million_usd=0.40,
        reasoning_tier="light",
    ),
    "openai/gpt-4.1-mini": ModelPricing(
        provider="openrouter",
        model_id="openai/gpt-4.1-mini",
        context_window=1047576,
        max_output_tokens=32768,
        input_price_per_million_usd=0.40,
        output_price_per_million_usd=1.60,
        reasoning_tier="medium",
    ),
    "google/gemini-2.5-flash-lite": ModelPricing(
        provider="openrouter",
        model_id="google/gemini-2.5-flash-lite",
        context_window=1048576,
        max_output_tokens=65536,
        input_price_per_million_usd=0.10,
        output_price_per_million_usd=0.40,
        reasoning_tier="light",
    ),
    "gemini-2.5-pro": ModelPricing(provider="gemini", model_id="gemini-2.5-pro", context_window=1048576, max_output_tokens=65536, input_price_per_million_usd=1.25, output_price_per_million_usd=10.00, reasoning_tier="heavy"),
    "gemini-2.5-flash": ModelPricing(provider="gemini", model_id="gemini-2.5-flash", context_window=1048576, max_output_tokens=65536, input_price_per_million_usd=0.15, output_price_per_million_usd=0.60, reasoning_tier="medium"),
    "gemini-2.5-flash-lite": ModelPricing(provider="gemini", model_id="gemini-2.5-flash-lite", context_window=1048576, max_output_tokens=65536, input_price_per_million_usd=0.10, output_price_per_million_usd=0.40, reasoning_tier="light"),
    "qwen/qwen3-235b-a22b-2507": ModelPricing(provider="openrouter", model_id="qwen/qwen3-235b-a22b-2507", context_window=262144, max_output_tokens=32768, input_price_per_million_usd=0.09, output_price_per_million_usd=0.55, reasoning_tier="heavy"),
    "deepseek/deepseek-v3.2": ModelPricing(provider="openrouter", model_id="deepseek/deepseek-v3.2", context_window=163840, max_output_tokens=32768, input_price_per_million_usd=0.26, output_price_per_million_usd=0.38, reasoning_tier="heavy"),
    "qwen/qwen3-coder-next": ModelPricing(provider="openrouter", model_id="qwen/qwen3-coder-next", context_window=262144, max_output_tokens=32768, input_price_per_million_usd=0.12, output_price_per_million_usd=0.80, reasoning_tier="medium"),
}


def estimate_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cached_tokens: int = 0,
) -> float:
    """Compute estimated USD cost from catalog rates (cached prompt tokens discounted 50%)."""
    spec = MODEL_PRICING_CATALOG.get(model_id)
    if spec is None:
        # Conservative fallback rate
        in_rate, out_rate = 0.25, 0.75
    else:
        in_rate = spec.input_price_per_million_usd
        out_rate = spec.output_price_per_million_usd

    billable_prompt = max(0, prompt_tokens - max(0, cached_tokens))
    cached_prompt = max(0, min(prompt_tokens, cached_tokens))
    cost = (
        (billable_prompt / 1_000_000.0) * in_rate
        + (cached_prompt / 1_000_000.0) * (in_rate * 0.5)
        + (max(0, completion_tokens) / 1_000_000.0) * out_rate
    )
    return round(cost, 8)


def estimate_messages_tokens(messages: Sequence[Dict[str, Any]]) -> int:
    """Fast character-based token upper estimate for pre-flight slot reservation."""
    total_chars = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total_chars += len(str(part.get("text", "")))
                else:
                    total_chars += len(str(part))
        else:
            total_chars += len(str(content))
    return max(16, (total_chars // 4) + 32)


class LLMRequest(BaseModel):
    messages: List[Dict[str, Any]]
    model: Optional[str] = None
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    response_format: Optional[Dict[str, Any]] = None
    cache_control: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timeout_seconds: Optional[float] = None
    tenant_id: str = "default"
    extra_body: Dict[str, Any] = Field(default_factory=dict)


class UsageMetrics(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    provider_reported_cost_usd: Optional[float] = None


class LLMResponse(BaseModel):
    content: str = ""
    model: str
    provider: str
    slot_id: str = "default"
    finish_reason: str = "stop"
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    latency_ms: float = 0.0
    cached: bool = False
    cache_tier: Optional[str] = None
    raw_id: Optional[str] = None


class BaseLLMProvider(ABC):
    """Async provider contract implemented by GroqPoolProvider and OpenRouterProvider."""

    provider_name: str = "base"

    @abstractmethod
    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a chat completion request asynchronously."""

    @abstractmethod
    def health_status(self) -> Dict[str, Any]:
        """Return safe, secret-free pool/provider telemetry."""

    async def aclose(self) -> None:
        """Release underlying HTTP connections."""
        return None


def create_provider(
    settings: "AWOSettings",
    *,
    provider_name: Optional[Literal["groq", "openrouter", "gemini"]] = None,
    groq_transport: Any = None,
    openrouter_transport: Any = None,
    gemini_transport: Any = None,
) -> BaseLLMProvider:
    """Instantiate active provider strictly from config (`groq`, `openrouter`, or `gemini`)."""
    from awo.providers.gemini import GeminiProvider
    from awo.providers.groq_pool import GroqPoolProvider
    from awo.providers.openrouter import OpenRouterProvider

    choice = provider_name or settings.llm_provider
    or_key = settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else ""
    gem_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    has_or = bool(or_key and not or_key.startswith("your_"))
    has_gem = bool(gem_key and not gem_key.startswith("your_"))
    groq_entries = settings.groq_key_entries()

    if choice == "gemini":
        return GeminiProvider(settings=settings, transport=gemini_transport)
    if choice == "openrouter":
        return OpenRouterProvider(settings=settings, transport=openrouter_transport)
    if choice == "groq":
        return GroqPoolProvider(settings=settings, transport=groq_transport)
    # "auto": prefer OpenRouter, then Gemini, then Groq
    if has_or:
        return OpenRouterProvider(settings=settings, transport=openrouter_transport)
    if has_gem:
        return GeminiProvider(settings=settings, transport=gemini_transport)
    if groq_entries:
        return GroqPoolProvider(settings=settings, transport=groq_transport)
    raise ProviderError(
        "No LLM provider credentials configured. Set GROQ_API_KEY(_1..N), GEMINI_API_KEY, or OPENROUTER_API_KEY."
    )


def create_target_agent_provider(
    settings: "AWOSettings",
    *,
    groq_transport: Any = None,
) -> BaseLLMProvider:
    """Instantiate isolated Groq provider strictly for replaying target dataset workflow agents."""
    from awo.providers.groq_pool import GroqPoolProvider

    return GroqPoolProvider(settings=settings, transport=groq_transport)
