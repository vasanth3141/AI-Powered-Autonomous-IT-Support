"""Unit tests for LogIntelligenceEngine across all 8 sample log scenarios."""

from pathlib import Path

import pytest

from backend.services.log_intelligence import LogIntelligenceEngine

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample_logs"


@pytest.mark.parametrize(
    ("filename", "expected_parser", "expected_category", "expected_severity"),
    [
        ("mysql_connection_refused.log", "plain_text", "database_connection", "critical"),
        ("http_500_internal_error.log", "json", "http_5xx", "high"),
        ("http_404_not_found.log", "plain_text", "http_4xx", "medium"),
        ("python_import_error.log", "python_traceback", "python_runtime", "high"),
        ("memory_exhaustion.log", "plain_text", "memory_cpu", "critical"),
        ("auth_failure.log", "plain_text", "auth_failure", "high"),
        ("database_timeout.log", "plain_text", "database_timeout", "high"),
        ("network_timeout.log", "plain_text", "network_timeout", "high"),
    ],
)
def test_sample_logs_end_to_end_intelligence(
    filename: str,
    expected_parser: str,
    expected_category: str,
    expected_severity: str,
) -> None:
    raw_logs = (SAMPLE_DIR / filename).read_text(encoding="utf-8")
    engine = LogIntelligenceEngine()
    redacted, report = engine.process(raw_logs, source=filename)

    assert report.parser_used == expected_parser
    assert report.classification.category == expected_category
    assert report.classification.severity == expected_severity
    assert report.total_entries >= 3
    assert len(report.top_patterns) >= 1
    assert len(report.groups) >= 1
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert "demo-only-placeholder-secret" not in redacted


def test_deduplication_and_grouping_counts() -> None:
    logs = (
        "2026-12-07 10:14:22 ERROR [api] Connection refused to 10.0.2.15:3306\n"
        "2026-12-07 10:14:23 ERROR [api] Connection refused to 10.0.2.15:3306\n"
        "2026-12-07 10:14:24 ERROR [api] Connection refused to 10.0.2.16:3306\n"
        "2026-12-07 10:14:25 INFO [api] Health check skipped\n"
    )
    engine = LogIntelligenceEngine()
    _, report = engine.process(logs, source="api")

    assert report.total_entries == 4
    assert report.unique_entries == 2
    assert report.duplicate_count == 2
    assert report.top_patterns[0].count == 3
    assert report.groups[0].first_seen is not None
    assert report.groups[0].last_seen is not None
