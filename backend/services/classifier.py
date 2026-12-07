"""Rule-based and hybrid (rules-first + LLM fallback) log classifiers."""

import logging
import re
from dataclasses import dataclass

from backend.llm.base import LLMProvider, LLMProviderError
from backend.llm.prompts import build_classification_prompt
from backend.schemas.incident import (
    ClassificationResult,
    LLMClassificationOutput,
    ParsedLogEntry,
    SeverityLevel,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ClassificationRule:
    name: str
    category: str
    severity: SeverityLevel
    confidence: float
    pattern: re.Pattern[str]


_RULES: tuple[_ClassificationRule, ...] = (
    _ClassificationRule(
        name="memory_exhaustion",
        category="memory_cpu",
        severity="critical",
        confidence=0.93,
        pattern=re.compile(
            r"(out of memory|oom-killer|memoryerror|cannot allocate memory|killed process|"
            r"cpu throttling|high cpu usage.*9\d%)",
            re.IGNORECASE,
        ),
    ),
    _ClassificationRule(
        name="database_connection",
        category="database_connection",
        severity="critical",
        confidence=0.94,
        pattern=re.compile(
            r"(can't connect to mysql|connection refused.*(?:3306|5432|mysql|postgres)|"
            r"operationalerror.*connect|econnrefused.*(?:3306|5432)|too many connections|"
            r"could not connect to server.*(?:5432|postgres)|password authentication failed for user)",
            re.IGNORECASE,
        ),
    ),
    _ClassificationRule(
        name="database_timeout",
        category="database_timeout",
        severity="high",
        confidence=0.90,
        pattern=re.compile(
            r"(lock wait timeout|statement timeout|query.*timed out|deadlock found|"
            r"canceling statement due to statement timeout|lost connection to mysql server during query)",
            re.IGNORECASE,
        ),
    ),
    _ClassificationRule(
        name="python_runtime",
        category="python_runtime",
        severity="high",
        confidence=0.91,
        pattern=re.compile(
            r"(traceback \(most recent call last\)|importerror|modulenotfounderror|"
            r"attributeerror|keyerror|typeerror|valueerror|zerodivisionerror|runtimeerror)",
            re.IGNORECASE,
        ),
    ),
    _ClassificationRule(
        name="auth_failure",
        category="auth_failure",
        severity="high",
        confidence=0.88,
        pattern=re.compile(
            r"(authentication failed|login failed|invalid credentials|access denied for user|"
            r"invalid token|jwt expired|signature has expired|unauthorized|\b401\b|\b403\b|forbidden)",
            re.IGNORECASE,
        ),
    ),
    _ClassificationRule(
        name="server_unavailable",
        category="server_unavailable",
        severity="critical",
        confidence=0.89,
        pattern=re.compile(
            r"(service unavailable|\b503\b|upstream host.*unreachable|no live upstreams|"
            r"health check failed|node notready|crashloopbackoff)",
            re.IGNORECASE,
        ),
    ),
    _ClassificationRule(
        name="network_timeout",
        category="network_timeout",
        severity="high",
        confidence=0.87,
        pattern=re.compile(
            r"(readtimeout|connecttimeout|connection timed out|gateway timeout|\b504\b|"
            r"econnreset|socket hang up|name or service not known|dns.*failed)",
            re.IGNORECASE,
        ),
    ),
    _ClassificationRule(
        name="http_5xx",
        category="http_5xx",
        severity="high",
        confidence=0.88,
        pattern=re.compile(r"(\b50[0-4]\b|internal server error|bad gateway)", re.IGNORECASE),
    ),
    _ClassificationRule(
        name="http_4xx",
        category="http_4xx",
        severity="medium",
        confidence=0.84,
        pattern=re.compile(r"(\b404\b|not found|\b400\b|bad request|\b422\b|\b429\b|too many requests)", re.IGNORECASE),
    ),
    _ClassificationRule(
        name="config_error",
        category="config_error",
        severity="medium",
        confidence=0.82,
        pattern=re.compile(
            r"(missing.*env|environment variable.*not set|configuration error|"
            r"invalid yaml|validationerror|key .* not configured)",
            re.IGNORECASE,
        ),
    ),
)

_LEVEL_FALLBACK_SEVERITY: dict[str, SeverityLevel] = {
    "CRITICAL": "critical",
    "ERROR": "high",
    "WARNING": "medium",
    "INFO": "info",
    "DEBUG": "low",
}


class LogClassifier:
    """Deterministic rules-first classifier for parsed log entries."""

    def classify_text(self, text: str, level: str = "INFO") -> ClassificationResult:
        """Classify a single log message or block."""
        for rule in _RULES:
            if rule.pattern.search(text):
                return ClassificationResult(
                    category=rule.category,
                    severity=rule.severity,
                    confidence=rule.confidence,
                    rule_matched=rule.name,
                    method="rule",
                )
        return ClassificationResult(
            category="unknown",
            severity=_LEVEL_FALLBACK_SEVERITY.get(level.upper(), "medium"),
            confidence=0.45,
            rule_matched=None,
            method="rule",
        )

    def classify(self, entries: list[ParsedLogEntry], raw_logs: str = "") -> ClassificationResult:
        """Classify a batch of parsed log entries into category and severity."""
        high_sev_lines = [e.raw_line for e in entries if e.level in {"CRITICAL", "ERROR"}]
        if high_sev_lines:
            high_sev_result = self.classify_text("\n".join(high_sev_lines), level="ERROR")
            if high_sev_result.rule_matched is not None:
                return high_sev_result

        prioritized = sorted(
            entries,
            key=lambda e: {"CRITICAL": 0, "ERROR": 1, "WARNING": 2, "INFO": 3, "DEBUG": 4}.get(e.level, 3),
        )
        combined_text = "\n".join(entry.raw_line for entry in prioritized) if prioritized else raw_logs
        highest_level = prioritized[0].level if prioritized else "INFO"
        return self.classify_text(combined_text, level=highest_level)


class HybridLogClassifier:
    """Rules-first classifier that delegates ambiguous logs to an LLMProvider."""

    def __init__(
        self,
        rule_classifier: LogClassifier | None = None,
        llm_provider: LLMProvider | None = None,
        confidence_threshold: float = 0.70,
    ) -> None:
        self._rules = rule_classifier or LogClassifier()
        self._llm = llm_provider
        self._threshold = confidence_threshold

    def classify_text(self, text: str, level: str = "INFO") -> ClassificationResult:
        """Delegate per-line pattern classification to deterministic rules."""
        return self._rules.classify_text(text, level=level)

    def classify(
        self, entries: list[ParsedLogEntry], raw_logs: str = ""
    ) -> ClassificationResult:
        """Classify using rules first; invoke LLM only for low-confidence or unknown cases."""
        rule_result = self._rules.classify(entries, raw_logs=raw_logs)
        if rule_result.rule_matched is not None and rule_result.confidence >= self._threshold:
            return rule_result

        if self._llm is None:
            return rule_result

        excerpt = "\n".join(e.raw_line for e in entries[:20]) or raw_logs[:3000]
        sys_prompt, usr_prompt = build_classification_prompt(
            redacted_logs_excerpt=excerpt,
            response_model=LLMClassificationOutput,
        )
        try:
            llm_out, _ = self._llm.generate_structured_with_usage(
                prompt=usr_prompt,
                response_model=LLMClassificationOutput,
                system_prompt=sys_prompt,
                raw_excerpt=excerpt,
            )
            return ClassificationResult(
                category=llm_out.category,
                severity=llm_out.severity,
                confidence=min(llm_out.confidence, 0.90),
                rule_matched=None,
                method="hybrid_llm",
                reasoning=llm_out.reasoning,
            )
        except LLMProviderError as exc:
            logger.warning("Hybrid LLM classification failed; keeping rule fallback: %s", exc)
            return rule_result.model_copy(update={"method": "fallback"})
