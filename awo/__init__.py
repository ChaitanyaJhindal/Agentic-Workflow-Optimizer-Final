"""
Agentic Workflow Optimizer (AWO) v2.1 — Framework-agnostic, structure-free AI optimization platform.
Zero dependency on CrewAI, LangGraph, LiteLLM, or heavy GPU embeddings.
"""

from awo.config import AWOSettings, mask_secret, scrub_secrets
from awo.drop_in import AWOOptimizer, optimize_anything
from awo.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    UsageMetrics,
    create_provider,
    create_target_agent_provider,
)

__version__ = "2.1.0"

__all__ = [
    "AWOOptimizer",
    "AWOSettings",
    "BaseLLMProvider",
    "LLMRequest",
    "LLMResponse",
    "UsageMetrics",
    "__version__",
    "create_provider",
    "create_target_agent_provider",
    "mask_secret",
    "optimize_anything",
    "scrub_secrets",
]
