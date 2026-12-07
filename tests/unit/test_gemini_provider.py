"""Offline unit tests for GeminiProvider retries, backoff, JSON repair, and secret safety."""

from types import SimpleNamespace
from typing import Any

import pytest

from backend.llm.base import (
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMValidationError,
)
from backend.llm.gemini_provider import GeminiProvider
from backend.schemas.incident import AnalysisPayload


class _FakeModels:
    def __init__(self, behaviors: list[Any]) -> None:
        self._behaviors = list(behaviors)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        next_item = self._behaviors.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _FakeClient:
    def __init__(self, behaviors: list[Any]) -> None:
        self.models = _FakeModels(behaviors)


def _fake_response(text: str, prompt_tok: int = 100, cand_tok: int = 50) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tok,
            candidates_token_count=cand_tok,
            total_token_count=prompt_tok + cand_tok,
        ),
    )


def test_gemini_provider_missing_key_raises_config_error() -> None:
    with pytest.raises(LLMConfigurationError):
        GeminiProvider(api_key="   ")


def test_gemini_provider_parses_fenced_json_and_tracks_usage() -> None:
    fenced = (
        "```json\n"
        '{"suspected_root_cause": "MySQL service stopped", "confidence_score": 0.85, '
        '"supporting_evidence": ["Connection refused on 3306"], '
        '"alternative_causes": ["Firewall block"], '
        '"recommendations": ["Check mysql status"]}\n'
        "```"
    )
    client = _FakeClient([_fake_response(fenced, prompt_tok=120, cand_tok=60)])
    provider = GeminiProvider(api_key="fake-key-999", client=client, base_backoff_seconds=0.0)

    result, usage = provider.generate_structured_with_usage("analyze", AnalysisPayload)
    assert result.suspected_root_cause == "MySQL service stopped"
    assert result.confidence_score == 0.85
    assert usage.prompt_tokens == 120
    assert usage.completion_tokens == 60
    assert usage.total_tokens == 180
    assert usage.repaired is False


def test_gemini_provider_repairs_invalid_json_output() -> None:
    invalid_json = '{"suspected_root_cause": "", "confidence_score": 2.5}'
    repaired_json = (
        '{"suspected_root_cause": "OOM kill in worker", "confidence_score": 0.88, '
        '"supporting_evidence": ["Killed process 4211"], '
        '"alternative_causes": ["Memory leak"], '
        '"recommendations": ["Increase container memory limit"]}'
    )
    client = _FakeClient(
        [
            _fake_response(invalid_json, prompt_tok=80, cand_tok=20),
            _fake_response(repaired_json, prompt_tok=90, cand_tok=40),
        ]
    )
    provider = GeminiProvider(
        api_key="fake-key-999", client=client, max_repair_attempts=1, base_backoff_seconds=0.0
    )

    result, usage = provider.generate_structured_with_usage("analyze", AnalysisPayload)
    assert result.suspected_root_cause == "OOM kill in worker"
    assert usage.repaired is True
    assert usage.attempts == 2
    assert usage.total_tokens == 230


def test_gemini_provider_raises_validation_error_when_repair_exhausted() -> None:
    client = _FakeClient([_fake_response("not-json"), _fake_response("still-not-json")])
    provider = GeminiProvider(
        api_key="fake-key-999", client=client, max_repair_attempts=1, base_backoff_seconds=0.0
    )

    with pytest.raises(LLMValidationError):
        provider.generate_structured_with_usage("analyze", AnalysisPayload)


def test_gemini_provider_retries_rate_limit_with_backoff_then_succeeds() -> None:
    valid = '{"suspected_root_cause": "DNS timeout", "confidence_score": 0.72}'
    sleep_calls: list[float] = []
    rate_err = RuntimeError("429 RESOURCE_EXHAUSTED")
    client = _FakeClient([rate_err, _fake_response(valid)])
    provider = GeminiProvider(
        api_key="fake-key-999",
        client=client,
        max_retries=2,
        base_backoff_seconds=0.5,
        sleep_fn=sleep_calls.append,
    )

    result, usage = provider.generate_structured_with_usage("analyze", AnalysisPayload)
    assert result.suspected_root_cause == "DNS timeout"
    assert usage.attempts == 2
    assert len(sleep_calls) == 1
    assert sleep_calls[0] >= 0.5


def test_gemini_provider_raises_rate_limit_and_timeout_after_exhaustion() -> None:
    client_rl = _FakeClient([RuntimeError("429 quota exceeded"), RuntimeError("429 quota exceeded")])
    provider_rl = GeminiProvider(
        api_key="fake-key-999", client=client_rl, max_retries=1, base_backoff_seconds=0.0
    )
    with pytest.raises(LLMRateLimitError):
        provider_rl.generate_structured_with_usage("analyze", AnalysisPayload)

    client_to = _FakeClient([TimeoutError("request timed out"), TimeoutError("request timed out")])
    provider_to = GeminiProvider(
        api_key="fake-key-999", client=client_to, max_retries=1, base_backoff_seconds=0.0
    )
    with pytest.raises(LLMTimeoutError):
        provider_to.generate_structured_with_usage("analyze", AnalysisPayload)


def test_gemini_provider_never_leaks_api_key_in_errors() -> None:
    secret_key = "AIzaSySecretKeyNeverLeak123456"
    client = _FakeClient([RuntimeError(f"Bad request with key {secret_key}")])
    provider = GeminiProvider(
        api_key=secret_key, client=client, max_retries=0, base_backoff_seconds=0.0
    )

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate_structured_with_usage("analyze", AnalysisPayload)

    assert secret_key not in str(exc_info.value)
    assert "[REDACTED_CREDENTIAL]" in str(exc_info.value)
