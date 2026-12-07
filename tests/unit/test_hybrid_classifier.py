"""Unit tests for HybridLogClassifier rules-first + LLM fallback routing."""

from backend.llm.base import LLMProvider, LLMProviderError, LLMUsage
from backend.llm.mock_provider import MockLLMProvider
from backend.services.classifier import HybridLogClassifier
from backend.services.log_parser import PlainTextLogParser


class _SpyLLMProvider(LLMProvider):
    def __init__(self, should_fail: bool = False) -> None:
        self.calls = 0
        self._should_fail = should_fail

    @property
    def model_name(self) -> str:
        return "spy-llm"

    def generate_structured_with_usage(self, prompt, response_model, system_prompt=None, **context):
        self.calls += 1
        if self._should_fail:
            raise LLMProviderError("simulated failure")
        return MockLLMProvider().generate_structured_with_usage(
            prompt, response_model, system_prompt=system_prompt, **context
        )


def test_hybrid_classifier_skips_llm_when_rule_confident() -> None:
    spy = _SpyLLMProvider()
    classifier = HybridLogClassifier(llm_provider=spy)
    parser = PlainTextLogParser()
    entries = parser.parse("2026-12-07 10:00:00 ERROR Can't connect to MySQL server on '10.0.0.1:3306'")

    result = classifier.classify(entries)
    assert result.category == "database_connection"
    assert result.method == "rule"
    assert spy.calls == 0


def test_hybrid_classifier_uses_llm_for_ambiguous_logs() -> None:
    spy = _SpyLLMProvider()
    classifier = HybridLogClassifier(llm_provider=spy)
    parser = PlainTextLogParser()
    entries = parser.parse("2026-12-07 10:00:00 ERROR No space left on device /var/log/app")

    result = classifier.classify(entries)
    assert spy.calls == 1
    assert result.method == "hybrid_llm"
    assert result.category == "memory_cpu"
    assert result.reasoning is not None


def test_hybrid_classifier_falls_back_gracefully_on_llm_error() -> None:
    spy = _SpyLLMProvider(should_fail=True)
    classifier = HybridLogClassifier(llm_provider=spy)
    parser = PlainTextLogParser()
    entries = parser.parse("2026-12-07 10:00:00 ERROR Worker exited unexpectedly with status 42")

    result = classifier.classify(entries)
    assert spy.calls == 1
    assert result.method == "fallback"
    assert result.category == "unknown"
