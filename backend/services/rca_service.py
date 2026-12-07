"""Dedicated Root Cause Analysis service producing ranked, evidence-backed hypotheses."""

from backend.llm.base import LLMProvider, LLMUsage
from backend.llm.prompts import build_incident_analysis_prompt
from backend.schemas.incident import (
    AnalysisPayload,
    LogIntelligenceReport,
    RootCauseHypothesis,
)

MAX_UNVERIFIED_CONFIDENCE = 0.95


class RootCauseAnalyzer:
    """Generates ranked root-cause hypotheses, missing telemetry, and verification steps."""

    def analyze(
        self,
        *,
        redacted_logs: str,
        report: LogIntelligenceReport,
        llm_provider: LLMProvider,
    ) -> tuple[AnalysisPayload, LLMUsage]:
        """Run structured RCA against redacted logs and enforce hypothesis-safety invariants."""
        entries = report.entries
        classification = report.classification

        evidence_lines = [
            entry.raw_line.strip()
            for entry in entries
            if entry.level in {"CRITICAL", "ERROR", "WARNING"}
        ] or [entry.raw_line.strip() for entry in entries[:3]]

        excerpt = "\n".join(entry.raw_line for entry in entries[:30]) or redacted_logs[:4000]
        patterns_summary = "\n".join(
            f"  - ({p.count}x, {p.severity}) {p.pattern}" for p in report.top_patterns[:5]
        )

        system_prompt, user_prompt = build_incident_analysis_prompt(
            category=classification.category,
            severity=classification.severity,
            parser_used=report.parser_used,
            unique_entries=report.unique_entries,
            duplicate_count=report.duplicate_count,
            redacted_logs_excerpt=excerpt,
            response_model=AnalysisPayload,
            top_patterns_summary=patterns_summary,
        )

        payload, usage = llm_provider.generate_structured_with_usage(
            prompt=user_prompt,
            response_model=AnalysisPayload,
            system_prompt=system_prompt,
            category=classification.category,
            severity=classification.severity,
            evidence_lines=evidence_lines,
        )

        normalized = self._enforce_invariants(payload, evidence_lines)
        return normalized, usage

    def _enforce_invariants(
        self, payload: AnalysisPayload, fallback_evidence: list[str]
    ) -> AnalysisPayload:
        """Ensure unverified hypotheses are never marked confirmed and are cleanly ranked."""
        evidence = payload.supporting_evidence or [line[:240] for line in fallback_evidence[:3] if line]
        capped_confidence = min(payload.confidence_score, MAX_UNVERIFIED_CONFIDENCE)

        hypotheses = list(payload.ranked_hypotheses)
        if not hypotheses:
            hypotheses = [
                RootCauseHypothesis(
                    rank=1,
                    hypothesis=payload.suspected_root_cause,
                    confidence=capped_confidence,
                    evidence=evidence[:3],
                    status="hypothesis",
                )
            ]
            for idx, alt in enumerate(payload.alternative_causes[:2], start=2):
                hypotheses.append(
                    RootCauseHypothesis(
                        rank=idx,
                        hypothesis=alt,
                        confidence=round(max(0.15, capped_confidence - 0.15 * (idx - 1)), 2),
                        evidence=[],
                        status="needs_verification",
                    )
                )

        # Sort descending by confidence and re-number ranks 1..N
        sorted_hypotheses = sorted(hypotheses, key=lambda h: h.confidence, reverse=True)
        normalized_hypotheses = [
            RootCauseHypothesis(
                rank=idx,
                hypothesis=h.hypothesis,
                confidence=min(h.confidence, MAX_UNVERIFIED_CONFIDENCE),
                evidence=h.evidence,
                status=h.status,
            )
            for idx, h in enumerate(sorted_hypotheses, start=1)
        ]

        missing_info = payload.missing_information or [
            "Surrounding INFO/DEBUG logs 5 minutes prior to the first error",
            "Host CPU/memory metrics and recent deployment/configuration diff",
        ]
        verification_steps = payload.verification_steps or [
            "Inspect service health and recent configuration changes (read-only)",
            "Correlate incident timestamp with upstream dependency metrics",
        ]

        return payload.model_copy(
            update={
                # Rule: never present an unverified hypothesis as confirmed root cause
                "is_confirmed": False,
                "confidence_score": capped_confidence,
                "supporting_evidence": evidence,
                "ranked_hypotheses": normalized_hypotheses,
                "missing_information": missing_info,
                "verification_steps": verification_steps,
            }
        )
