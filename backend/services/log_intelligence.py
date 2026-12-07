"""Log intelligence engine: redaction, parsing, deduplication, pattern grouping, and classification."""

import hashlib
import re
from collections import defaultdict

from backend.schemas.incident import (
    LogGroup,
    LogIntelligenceReport,
    LogPatternSummary,
    ParsedLogEntry,
    SeverityLevel,
)
from backend.services.classifier import HybridLogClassifier, LogClassifier
from backend.services.log_parser import LogParserRegistry
from backend.services.redactor import LogRedactor

_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE)
_IP_PORT_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_NUM_RE = re.compile(r"\b\d+\b")
_WS_RE = re.compile(r"\s+")

_SEVERITY_RANK: dict[SeverityLevel, int] = {
    "critical": 5,
    "high": 4,
    "medium": 3,
    "low": 2,
    "info": 1,
}


def normalize_pattern(message: str) -> str:
    """Normalize variable tokens (UUIDs, IPs, hex, numbers) into a stable pattern template."""
    text = _UUID_RE.sub("<UUID>", message)
    text = _HEX_RE.sub("<HEX>", text)
    text = _IP_PORT_RE.sub("<HOST>", text)
    text = _NUM_RE.sub("<NUM>", text)
    return _WS_RE.sub(" ", text).strip()


class LogIntelligenceEngine:
    """Coordinates redaction, pluggable parsing, deduplication, grouping, and classification."""

    def __init__(
        self,
        redactor: LogRedactor | None = None,
        registry: LogParserRegistry | None = None,
        classifier: LogClassifier | HybridLogClassifier | None = None,
    ) -> None:
        self._redactor = redactor or LogRedactor()
        self._registry = registry or LogParserRegistry()
        self._classifier = classifier or LogClassifier()

    def process(self, raw_logs: str, source: str = "manual") -> tuple[str, LogIntelligenceReport]:
        """Redact secrets/PII, parse logs, dedupe, group, and classify.

        Returns (redacted_text, LogIntelligenceReport).
        """
        redaction = self._redactor.redact(raw_logs)
        parser_used, entries = self._registry.parse(redaction.redacted_text, source=source)

        pattern_buckets: dict[str, list[ParsedLogEntry]] = defaultdict(list)
        for entry in entries:
            sig = normalize_pattern(entry.message)
            pattern_buckets[sig].append(entry)

        unique_count = len(pattern_buckets)
        duplicate_count = max(0, len(entries) - unique_count)

        top_patterns: list[LogPatternSummary] = []
        groups: list[LogGroup] = []

        # Sort buckets by frequency descending, then severity descending
        sorted_buckets = sorted(
            pattern_buckets.items(),
            key=lambda kv: (
                len(kv[1]),
                max(_SEVERITY_RANK[self._classifier.classify_text(e.raw_line, e.level).severity] for e in kv[1]),
            ),
            reverse=True,
        )

        for sig, bucket_entries in sorted_buckets[:10]:
            rep = bucket_entries[0]
            cls = self._classifier.classify_text(rep.raw_line, level=rep.level)
            timestamps = [e.timestamp for e in bucket_entries if e.timestamp is not None]
            first_seen = min(timestamps) if timestamps else None
            last_seen = max(timestamps) if timestamps else None

            top_patterns.append(
                LogPatternSummary(
                    pattern=sig[:240],
                    count=len(bucket_entries),
                    severity=cls.severity,
                    sample_message=rep.message[:240],
                )
            )
            group_hash = hashlib.sha256(f"{cls.category}:{sig}".encode()).hexdigest()[:12]
            groups.append(
                LogGroup(
                    group_id=f"grp-{group_hash}",
                    category=cls.category,
                    severity=cls.severity,
                    signature=sig[:240],
                    count=len(bucket_entries),
                    first_seen=first_seen,
                    last_seen=last_seen,
                    sample_lines=[e.raw_line[:300] for e in bucket_entries[:2]],
                )
            )

        classification = self._classifier.classify(entries, raw_logs=redaction.redacted_text)
        report = LogIntelligenceReport(
            parser_used=parser_used,
            total_entries=len(entries),
            unique_entries=unique_count,
            duplicate_count=duplicate_count,
            redaction_count=redaction.redaction_count,
            redacted_types=redaction.redacted_types,
            entries=entries,
            top_patterns=top_patterns,
            groups=groups,
            classification=classification,
        )
        return redaction.redacted_text, report
