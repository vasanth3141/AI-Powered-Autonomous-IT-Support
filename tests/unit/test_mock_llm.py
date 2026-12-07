"""Unit tests for LLMProvider factory and MockLLMProvider."""

import pytest

from backend.llm.base import LLMConfigurationError
from backend.llm.factory import get_llm_provider
from backend.llm.gemini_provider import GeminiProvider
from backend.llm.mock_provider import MockLLMProvider
from backend.schemas.incident import AnalysisPayload
from config.settings import Settings


def test_mock_llm_returns_validated_analysis_and_usage() -> None:
    provider = MockLLMProvider()
    result, usage = provider.generate_structured_with_usage(
        prompt="Can't connect to MySQL server on 10.0.2.15:3306",
        response_model=AnalysisPayload,
        category="database_connection",
        evidence_lines=["2026-12-07 10:14:22 ERROR Can't connect to MySQL"],
    )

    assert isinstance(result, AnalysisPayload)
    assert result.suspected_root_cause
    assert 0.0 <= result.confidence_score <= 1.0
    assert len(result.supporting_evidence) == 1
    assert usage.model_name == "mock-sre-analyzer-v1"
    assert usage.attempts == 1
    assert usage.repaired is False


def test_factory_requires_api_key_for_gemini() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key="")
    with pytest.raises(LLMConfigurationError):
        get_llm_provider(settings)


def test_factory_constructs_gemini_provider_when_key_present() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key="test-fake-key-123456")
    provider = get_llm_provider(settings)
    assert isinstance(provider, GeminiProvider)
    assert provider.model_name == settings.gemini_model
