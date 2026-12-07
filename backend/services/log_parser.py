"""Extensible log parser registry supporting JSON, Python tracebacks, and plain text."""

import json
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from backend.schemas.incident import ParsedLogEntry

_PLAIN_LOG_PATTERN = re.compile(
    r"^(?:\[(?P<bracket_ts>\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)\]|"
    r"(?P<iso_ts>\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)|"
    r"(?P<clf_ts>\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}\s*[+-]\d{4}))?"
    r"\s*(?:\[?(?P<level>CRITICAL|FATAL|ERROR|ERR|WARNING|WARN|INFO|DEBUG)\]?)?"
    r"\s*(?:\[(?P<component>[^\]]+)\])?"
    r"\s*[-:]?\s*(?P<message>.+)$",
    re.IGNORECASE,
)

_TRACEBACK_HEADER = re.compile(r"Traceback \(most recent call last\):", re.IGNORECASE)
_FRAME_LINE = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+)$')
_EXCEPTION_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Exit|Interrupt))(?::\s*(.*))?$")
_LEADING_TS = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)"
    r"(?:\s+\[?(CRITICAL|FATAL|ERROR|ERR|WARNING|WARN|INFO|DEBUG)\]?)?"
    r"(?:\s+\[([^\]]+)\])?\s*(.*)$",
    re.IGNORECASE,
)

_LEVEL_NORMALIZATION = {
    "FATAL": "CRITICAL",
    "CRIT": "CRITICAL",
    "CRITICAL": "CRITICAL",
    "ERR": "ERROR",
    "ERROR": "ERROR",
    "WARN": "WARNING",
    "WARNING": "WARNING",
    "INFO": "INFO",
    "DEBUG": "DEBUG",
}


def normalize_timestamp(value: Any) -> datetime | None:
    """Normalize ISO8601, CLF, or epoch timestamps into UTC-aware datetime objects."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ts_val = value / 1000.0 if value > 1e12 else float(value)
        try:
            return datetime.fromtimestamp(ts_val, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None

    text = str(value).strip()
    if not text:
        return None

    # Common Log Format: 07/Dec/2026:10:14:22 +0000
    try:
        dt = datetime.strptime(text, "%d/%b/%Y:%H:%M:%S %z")
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    normalized = text.replace(",", ".").replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _normalize_level(raw_level: Any, fallback_text: str = "") -> str:
    if raw_level is not None:
        key = str(raw_level).strip().upper()
        if key in _LEVEL_NORMALIZATION:
            return _LEVEL_NORMALIZATION[key]
    return _infer_level(fallback_text)


def _infer_level(text: str) -> str:
    upper = text.upper()
    if any(tok in upper for tok in ("FATAL", "CRITICAL", "OUTOFMEMORY", "MEMORYERROR", "KILLED PROCESS")):
        return "CRITICAL"
    if any(
        tok in upper
        for tok in (
            "ERROR",
            "EXCEPTION",
            "TRACEBACK",
            "REFUSED",
            "FAILED",
            "DENIED",
            "TIMEOUT",
            "TIMED OUT",
            " 500 ",
            " 502 ",
            " 503 ",
            " 504 ",
        )
    ):
        return "ERROR"
    if "WARN" in upper or " 404 " in upper or " 429 " in upper:
        return "WARNING"
    return "INFO"


class BaseLogParser(ABC):
    """Abstract interface for format-specific log parsers."""

    name: str = "base"

    @abstractmethod
    def can_parse(self, raw_logs: str) -> bool:
        """Return True if this parser handles the given log payload."""

    @abstractmethod
    def parse(self, raw_logs: str, source: str = "manual") -> list[ParsedLogEntry]:
        """Parse raw log text into normalized ParsedLogEntry records."""


class JsonLogParser(BaseLogParser):
    """Parser for structured JSON objects, JSON arrays, and NDJSON log lines."""

    name = "json"

    def can_parse(self, raw_logs: str) -> bool:
        stripped = raw_logs.strip()
        if not stripped:
            return False
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                json.loads(stripped)
                return True
            except json.JSONDecodeError:
                pass
        # Check NDJSON (every non-empty line is a JSON object)
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        if not lines:
            return False
        parsed_count = 0
        for line in lines[:5]:
            if not line.startswith("{"):
                return False
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    parsed_count += 1
            except json.JSONDecodeError:
                return False
        return parsed_count > 0

    def parse(self, raw_logs: str, source: str = "manual") -> list[ParsedLogEntry]:
        stripped = raw_logs.strip()
        entries: list[ParsedLogEntry] = []

        records: list[tuple[int, dict[str, Any], str]] = []
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                records.append((1, loaded, stripped))
            elif isinstance(loaded, list):
                for idx, item in enumerate(loaded, start=1):
                    if isinstance(item, dict):
                        records.append((idx, item, json.dumps(item)))
        except json.JSONDecodeError:
            for idx, line in enumerate(stripped.splitlines(), start=1):
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    obj = json.loads(line_s)
                    if isinstance(obj, dict):
                        records.append((idx, obj, line_s))
                except json.JSONDecodeError:
                    entries.append(
                        ParsedLogEntry(
                            level=_infer_level(line_s),
                            message=line_s,
                            raw_line=line_s,
                            source=source,
                            line_number=idx,
                            parser_name=self.name,
                        )
                    )

        for idx, obj, raw in records:
            ts_val = (
                obj.get("timestamp")
                or obj.get("@timestamp")
                or obj.get("ts")
                or obj.get("time")
                or obj.get("created_at")
            )
            msg_val = (
                obj.get("message")
                or obj.get("msg")
                or obj.get("error")
                or obj.get("event")
                or obj.get("detail")
                or raw
            )
            status_code = obj.get("status") or obj.get("status_code")
            if status_code is not None and str(status_code) not in str(msg_val):
                msg_text = f"{msg_val} (status={status_code})"
            else:
                msg_text = str(msg_val)

            raw_level = obj.get("level") or obj.get("severity") or obj.get("lvl")
            if raw_level is None and isinstance(status_code, int):
                if status_code >= 500:
                    raw_level = "ERROR"
                elif status_code >= 400:
                    raw_level = "WARNING"

            entry_source = str(obj.get("service") or obj.get("logger") or obj.get("source") or source)
            metadata = {
                k: v
                for k, v in obj.items()
                if k not in {"timestamp", "@timestamp", "ts", "time", "message", "msg", "level", "severity"}
            }
            entries.append(
                ParsedLogEntry(
                    timestamp=normalize_timestamp(ts_val),
                    level=_normalize_level(raw_level, msg_text),
                    message=msg_text,
                    raw_line=raw,
                    source=entry_source,
                    line_number=idx,
                    parser_name=self.name,
                    metadata=metadata,
                )
            )
        return entries


class PlainTextLogParser(BaseLogParser):
    """Line-oriented parser for standard application, database, and server logs."""

    name = "plain_text"

    def can_parse(self, raw_logs: str) -> bool:
        return bool(raw_logs and raw_logs.strip())

    def parse(self, raw_logs: str, source: str = "manual") -> list[ParsedLogEntry]:
        entries: list[ParsedLogEntry] = []
        for idx, raw_line in enumerate(raw_logs.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            entries.append(self.parse_line(stripped, raw_line, idx, source))
        return entries

    def parse_line(self, stripped: str, raw_line: str, line_number: int, source: str) -> ParsedLogEntry:
        match = _PLAIN_LOG_PATTERN.match(stripped)
        if not match:
            return ParsedLogEntry(
                level=_infer_level(stripped),
                message=stripped,
                raw_line=raw_line,
                source=source,
                line_number=line_number,
                parser_name=self.name,
            )

        raw_ts = match.group("bracket_ts") or match.group("iso_ts") or match.group("clf_ts")
        ts = normalize_timestamp(raw_ts)
        level = _normalize_level(match.group("level"), stripped)
        component = match.group("component")
        message = (match.group("message") or stripped).strip()
        entry_source = component.strip() if component else source

        return ParsedLogEntry(
            timestamp=ts,
            level=level,
            message=message,
            raw_line=raw_line,
            source=entry_source,
            line_number=line_number,
            parser_name=self.name,
        )


class PythonTracebackParser(BaseLogParser):
    """Parser that extracts multi-line Python tracebacks alongside surrounding log lines."""

    name = "python_traceback"

    def __init__(self) -> None:
        self._plain = PlainTextLogParser()

    def can_parse(self, raw_logs: str) -> bool:
        return bool(_TRACEBACK_HEADER.search(raw_logs))

    def parse(self, raw_logs: str, source: str = "manual") -> list[ParsedLogEntry]:
        lines = raw_logs.splitlines()
        entries: list[ParsedLogEntry] = []
        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue

            if _TRACEBACK_HEADER.search(stripped):
                start_line = i + 1
                block_lines = [line]
                frames: list[str] = []
                exc_type: str | None = None
                exc_msg: str = ""
                ts: datetime | None = None
                entry_source = source
                level = "ERROR"

                lead = _LEADING_TS.match(stripped)
                if lead:
                    ts = normalize_timestamp(lead.group(1))
                    if lead.group(2):
                        level = _normalize_level(lead.group(2), stripped)
                    if lead.group(3):
                        entry_source = lead.group(3).strip()

                i += 1
                while i < n:
                    cur = lines[i]
                    cur_s = cur.strip()
                    if not cur_s:
                        break
                    block_lines.append(cur)
                    frame_m = _FRAME_LINE.match(cur)
                    if frame_m:
                        frames.append(f"{frame_m.group(1)}:{frame_m.group(2)} in {frame_m.group(3)}")
                    else:
                        exc_m = _EXCEPTION_LINE.match(cur_s)
                        if exc_m and not cur.startswith((" ", "\t")):
                            exc_type = exc_m.group(1)
                            exc_msg = (exc_m.group(2) or "").strip()
                            i += 1
                            break
                        # Handle indented chained or caret lines
                    if cur_s.startswith("During handling of the above exception") or cur_s.startswith(
                        "The above exception was the direct cause"
                    ):
                        i += 1
                        continue
                    # Stop if a new timestamped log line starts
                    if i > start_line and _LEADING_TS.match(cur_s) and not cur.startswith((" ", "\t")):
                        block_lines.pop()
                        break
                    i += 1

                if not exc_type and len(block_lines) > 1:
                    last_s = block_lines[-1].strip()
                    exc_m = _EXCEPTION_LINE.match(last_s)
                    if exc_m:
                        exc_type = exc_m.group(1)
                        exc_msg = (exc_m.group(2) or "").strip()

                summary_msg = f"{exc_type}: {exc_msg}".strip(": ") if exc_type else "Python Traceback"
                entries.append(
                    ParsedLogEntry(
                        timestamp=ts,
                        level=level,
                        message=summary_msg,
                        raw_line="\n".join(block_lines),
                        source=entry_source,
                        line_number=start_line,
                        parser_name=self.name,
                        is_stack_trace=True,
                        exception_type=exc_type,
                        stack_frames=frames,
                    )
                )
                continue

            entries.append(self._plain.parse_line(stripped, line, i + 1, source))
            i += 1

        return entries


class LogParserRegistry:
    """Plugin registry that selects the appropriate log parser for a payload."""

    def __init__(self, parsers: list[BaseLogParser] | None = None) -> None:
        self._parsers: list[BaseLogParser] = parsers or [
            JsonLogParser(),
            PythonTracebackParser(),
            PlainTextLogParser(),
        ]

    def register(self, parser: BaseLogParser, priority: int = 0) -> None:
        """Register a custom parser plugin at the requested priority index."""
        self._parsers.insert(priority, parser)

    @property
    def registered_parsers(self) -> list[str]:
        return [p.name for p in self._parsers]

    def parse(self, raw_logs: str, source: str = "manual") -> tuple[str, list[ParsedLogEntry]]:
        """Select the first matching parser and return (parser_name, parsed_entries)."""
        for parser in self._parsers:
            if parser.can_parse(raw_logs):
                return parser.name, parser.parse(raw_logs, source=source)
        return "none", []
