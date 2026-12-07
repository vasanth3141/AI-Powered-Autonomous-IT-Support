"""Factory for constructing the configured LLMProvider."""

from backend.llm.base import LLMProvider, LLMProviderError
from backend.llm.gemini_provider import GeminiProvider
from backend.llm.mock_provider import MockLLMProvider
from config.settings import Settings, get_settings


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Return the configured LLMProvider instance."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "mock":
        return MockLLMProvider()
    if cfg.llm_provider == "gemini":
        return GeminiProvider(
            api_key=cfg.gemini_api_key,
            model=cfg.gemini_model,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
    raise LLMProviderError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider}")
