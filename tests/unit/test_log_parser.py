"""Unit tests for pluggable log parsers and LogParserRegistry."""

from datetime import timezone

from backend.schemas.incident import ParsedLogEntry
from backend.services.log_parser import (
    BaseLogParser,
    JsonLogParser,
    LogParserRegistry,
    PlainTextLogParser,
    PythonTracebackParser,
    normalize_timestamp,
)


def test_parse_timestamped_lines_and_clf_utc() -> None:
    parser = PlainTextLogParser()
    logs = (
        "2026-12-07 10:14:22,500 ERROR [orders-api] Connection refused on port 3306\n"
        "2026-12-07 10:14:23 WARN [orders-api] Retrying database pool\n"
    )
    entries = parser.parse(logs, source="orders-api")

    assert len(entries) == 2
    assert entries[0].timestamp is not None
    assert entries[0].timestamp.tzinfo == timezone.utc
    assert entries[0].level == "ERROR"
    assert entries[0].source == "orders-api"
    assert "Connection refused" in entries[0].message
    assert entries[1].level == "WARNING"

    clf_dt = normalize_timestamp("07/Dec/2026:10:14:22 +0200")
    assert clf_dt is not None
    assert clf_dt.hour == 8
    assert clf_dt.tzinfo == timezone.utc


def test_parse_unstructured_and_blank_lines() -> None:
    parser = PlainTextLogParser()
    logs = "\n   \nModuleNotFoundError: No module named 'foo'\n"
    entries = parser.parse(logs)

    assert len(entries) == 1
    assert entries[0].level == "ERROR"
    assert entries[0].timestamp is None
    assert "ModuleNotFoundError" in entries[0].message


def test_json_parser_ndjson_and_array() -> None:
    parser = JsonLogParser()
    ndjson = (
        '{"timestamp":"2026-12-07T10:18:01Z","level":"ERROR","service":"gateway","message":"Internal error","status":500}\n'
        '{"ts":1796638682,"severity":"WARNING","service":"gateway","msg":"Slow upstream"}\n'
    )
    assert parser.can_parse(ndjson)
    entries = parser.parse(ndjson)

    assert len(entries) == 2
    assert entries[0].parser_name == "json"
    assert entries[0].level == "ERROR"
    assert entries[0].source == "gateway"
    assert "500" in entries[0].message
    assert entries[1].timestamp is not None
    assert entries[1].level == "WARNING"


def test_python_traceback_parser_extracts_multiline_block() -> None:
    parser = PythonTracebackParser()
    raw = (
        "2026-12-07 10:22:08 INFO [worker] Booting\n"
        "2026-12-07 10:22:10 CRITICAL [worker] Traceback (most recent call last):\n"
        '  File "/app/worker.py", line 14, in <module>\n'
        "    import missing_pkg\n"
        "ModuleNotFoundError: No module named 'missing_pkg'\n"
        "2026-12-07 10:22:11 ERROR [worker] Worker exited\n"
    )
    assert parser.can_parse(raw)
    entries = parser.parse(raw)

    assert len(entries) == 3
    tb_entry = entries[1]
    assert tb_entry.is_stack_trace is True
    assert tb_entry.exception_type == "ModuleNotFoundError"
    assert tb_entry.level == "CRITICAL"
    assert len(tb_entry.stack_frames) == 1
    assert "/app/worker.py:14" in tb_entry.stack_frames[0]


def test_parser_registry_allows_custom_plugin() -> None:
    class CustomParser(BaseLogParser):
        name = "custom_kv"

        def can_parse(self, raw_logs: str) -> bool:
            return raw_logs.startswith("CUSTOM|")

        def parse(self, raw_logs: str, source: str = "manual") -> list[ParsedLogEntry]:
            return [ParsedLogEntry(level="ERROR", message=raw_logs, raw_line=raw_logs, source=source, parser_name=self.name)]

    registry = LogParserRegistry()
    registry.register(CustomParser(), priority=0)
    parser_name, entries = registry.parse("CUSTOM|boom")

    assert parser_name == "custom_kv"
    assert len(entries) == 1
