"""Secret and PII redaction applied prior to LLM calls and database persistence."""

import re
from dataclasses import dataclass

from backend.schemas.incident import RedactionResult


@dataclass(frozen=True)
class _RedactionRule:
    label: str
    pattern: re.Pattern[str]
    replacement: str


_REDACTION_RULES: tuple[_RedactionRule, ...] = (
    _RedactionRule(
        label="jwt_or_bearer_token",
        pattern=re.compile(r"(Bearer\s+)[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+", re.IGNORECASE),
        replacement=r"\1[REDACTED_JWT]",
    ),
    _RedactionRule(
        label="bearer_token",
        pattern=re.compile(r"(Bearer\s+)[A-Za-z0-9\-_.~+/=]{12,}", re.IGNORECASE),
        replacement=r"\1[REDACTED_TOKEN]",
    ),
    _RedactionRule(
        label="dsn_credentials",
        pattern=re.compile(
            r"((?:postgres(?:ql)?|mysql(?:\+\w+)?|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@]+:)([^@\s]+)(@)",
            re.IGNORECASE,
        ),
        replacement=r"\1[REDACTED_PASSWORD]\3",
    ),
    _RedactionRule(
        label="api_key_prefix",
        pattern=re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{16,}|ghp_[0-9A-Za-z]{20,}|AKIA[0-9A-Z]{16})\b"),
        replacement="[REDACTED_API_KEY]",
    ),
    _RedactionRule(
        label="kv_secret",
        pattern=re.compile(
            r"(\b(?:password|passwd|pwd|secret|api_key|apikey|access_token|refresh_token|auth_token|private_key)\b\s*[:=]\s*['\"]?)([^'\",\s;}\]]+)",
            re.IGNORECASE,
        ),
        replacement=r"\1[REDACTED]",
    ),
    _RedactionRule(
        label="email",
        pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        replacement="[REDACTED_EMAIL]",
    ),
    _RedactionRule(
        label="ssn",
        pattern=re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        replacement="[REDACTED_SSN]",
    ),
    _RedactionRule(
        label="credit_card",
        pattern=re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        replacement="[REDACTED_CARD]",
    ),
)


class LogRedactor:
    """Redacts credentials, tokens, DSN passwords, and PII from log payloads."""

    def redact(self, text: str) -> RedactionResult:
        """Return redacted text along with counts and matched rule labels."""
        if not text:
            return RedactionResult(redacted_text="", redaction_count=0, redacted_types=[])

        current = text
        total_count = 0
        matched_types: list[str] = []

        for rule in _REDACTION_RULES:
            current, n = rule.pattern.subn(rule.replacement, current)
            if n > 0:
                total_count += n
                matched_types.append(rule.label)

        return RedactionResult(
            redacted_text=current,
            redaction_count=total_count,
            redacted_types=matched_types,
        )
