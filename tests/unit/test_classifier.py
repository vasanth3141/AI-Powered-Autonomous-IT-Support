"""Unit tests for rule-based LogClassifier."""

import pytest

from backend.services.classifier import LogClassifier
from backend.services.log_parser import PlainTextLogParser


@pytest.mark.parametrize(
    ("raw_log", "expected_category", "expected_severity"),
    [
        (
            "OperationalError: (2003, \"Can't connect to MySQL server on '10.0.2.15:3306'\")",
            "database_connection",
            "critical",
        ),
        (
            "2026-12-07 10:00:00 ERROR POST /checkout returned 500 Internal Server Error",
            "http_5xx",
            "high",
        ),
        (
            "Traceback (most recent call last):\nModuleNotFoundError: No module named 'x'",
            "python_runtime",
            "high",
        ),
        (
            "CRITICAL kernel: Out of memory: Killed process 4211 (python)",
            "memory_cpu",
            "critical",
        ),
        (
            "2026-12-07 10:00:00 INFO Health check passed cleanly",
            "unknown",
            "info",
        ),
    ],
)
def test_classifier_categories(
    raw_log: str, expected_category: str, expected_severity: str
) -> None:
    parser = PlainTextLogParser()
    classifier = LogClassifier()

    entries = parser.parse(raw_log)
    result = classifier.classify(entries, raw_logs=raw_log)

    assert result.category == expected_category
    assert result.severity == expected_severity
    assert 0.0 <= result.confidence <= 1.0
