"""Unit tests for RootCauseAnalyzer invariants, hypothesis ranking, and evidence."""

from backend.llm.base import LLMProvider, LLMUsage
from backend.llm.mock_provider import MockLLMProvider
from backend.schemas.incident import AnalysisPayload, RootCauseHypothesis
from backend.services.log_intelligence import LogIntelligenceEngine
from backend.services.rca_service import MAX_UNVERIFIED_CONFIDENCE, RootCauseAnalyzer


class _OverconfidentLLM(LLMProvider):
    @property
    def model_name(self) -> str:
        return "overconfident-mock"

    def generate_structured_with_usage(self, prompt, response_model, system_prompt=None, **context):
        payload = AnalysisPayload(
            suspected_root_cause="Primary hypothesis",
            confidence_score=1.0,
            is_confirmed=True,  # Must be overridden to False by RootCauseAnalyzer
            ranked_hypotheses=[
                RootCauseHypothesis(rank=1, hypothesis="Lower confidence", confidence=0.40, evidence=[]),
                RootCauseHypothesis(rank=2, hypothesis="Higher confidence", confidence=1.0, evidence=["line 1"]),
            ],
            supporting_evidence=[],
            alternative_causes=["Alt cause"],
            missing_information=[],
            verification_steps=[],
            recommendations=["Check health"],
        )
        return payload, LLMUsage(model_name=self.model_name)


def test_rca_analyzer_enforces_unconfirmed_and_ranks_hypotheses() -> None:
    raw = "2026-12-07 10:14:22 ERROR [orders-api] Can't connect to MySQL server on '10.0.2.15:3306'"
    redacted, report = LogIntelligenceEngine().process(raw, source="orders-api")
    analyzer = RootCauseAnalyzer()

    payload, _ = analyzer.analyze(
        redacted_logs=redacted,
        report=report,
        llm_provider=_OverconfidentLLM(),
    )

    assert payload.is_confirmed is False
    assert payload.confidence_score <= MAX_UNVERIFIED_CONFIDENCE
    assert payload.ranked_hypotheses[0].hypothesis == "Higher confidence"
    assert payload.ranked_hypotheses[0].rank == 1
    assert payload.ranked_hypotheses[1].rank == 2
    assert len(payload.supporting_evidence) >= 1
    assert len(payload.missing_information) >= 1
    assert len(payload.verification_steps) >= 1


def test_rca_analyzer_with_mock_provider_produces_complete_payload() -> None:
    raw = "2026-12-07 10:18:01 ERROR [gateway] POST /checkout returned 500 Internal Server Error"
    redacted, report = LogIntelligenceEngine().process(raw, source="gateway")
    analyzer = RootCauseAnalyzer()

    payload, usage = analyzer.analyze(
        redacted_logs=redacted,
        report=report,
        llm_provider=MockLLMProvider(),
    )

    assert payload.is_confirmed is False
    assert len(payload.ranked_hypotheses) >= 2
    assert payload.ranked_hypotheses[0].confidence >= payload.ranked_hypotheses[1].confidence
    assert usage.model_name == "mock-sre-analyzer-v1"
