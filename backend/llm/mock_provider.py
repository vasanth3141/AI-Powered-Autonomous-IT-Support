"""Deterministic offline MockLLMProvider for tests and no-key development."""

import time
from collections.abc import Iterator
from typing import TypeVar

from pydantic import BaseModel

from backend.llm.base import LLMProvider, LLMUsage
from backend.schemas.incident import LLMClassificationOutput
from backend.schemas.rag import GroundedRAGAnswer
from backend.schemas.workflow import RecommendationOutput, VerificationResult

T = TypeVar("T", bound=BaseModel)

_CATEGORY_TEMPLATES: dict[str, dict[str, object]] = {
    "database_connection": {
        "suspected_root_cause": (
            "Application failed to establish a TCP connection to the database server "
            "(service down, wrong host/port, or exhausted connection pool)."
        ),
        "confidence_score": 0.78,
        "alternative_causes": [
            "Firewall or security group rule blocking database port (3306/5432).",
            "Database server reached max_connections limit under load spike.",
        ],
        "missing_information": [
            "Database server process status and active connection count",
            "Network reachability / security group rules between app and DB host",
        ],
        "verification_steps": [
            "Check database service status and listening sockets (read-only)",
            "Inspect DB error log around the first failed connection timestamp",
        ],
        "recommendations": [
            "Verify database service health and listening socket (read-only status check).",
            "Validate DB host, port, and connection pool settings in environment config.",
            "Inspect database error logs around the incident timestamp before restarting.",
        ],
    },
    "database_timeout": {
        "suspected_root_cause": (
            "Database query exceeded lock wait or statement timeout due to blocking transaction or missing index."
        ),
        "confidence_score": 0.74,
        "alternative_causes": [
            "Sudden table bloat or stale query planner statistics.",
            "External backup or batch job holding long-lived locks.",
        ],
        "missing_information": [
            "Active lock tree / pg_stat_activity or SHOW PROCESSLIST snapshot",
            "Query EXPLAIN ANALYZE plan for the slow table",
        ],
        "verification_steps": [
            "Run read-only active query / lock wait inspection",
            "Capture EXPLAIN plan for the timed-out statement",
        ],
        "recommendations": [
            "Check active long-running queries and lock waits (read-only diagnostic query).",
            "Capture EXPLAIN plan for the slow statement before modifying indexes.",
        ],
    },
    "python_runtime": {
        "suspected_root_cause": (
            "Unhandled Python exception during application startup or request execution "
            "(missing dependency, bad import path, or unexpected data type)."
        ),
        "confidence_score": 0.80,
        "alternative_causes": [
            "Virtual environment mismatch or incomplete deployment artifact.",
            "Recent code change referencing an uninitialized attribute or key.",
        ],
        "missing_information": [
            "Installed package list (`pip freeze`) in the failing container/venv",
            "Git commit SHA deployed just prior to the failure",
        ],
        "verification_steps": [
            "Inspect installed dependencies in the target environment",
            "Verify the failing module import path and recent commit diff",
        ],
        "recommendations": [
            "Verify installed package versions in the active virtual environment.",
            "Inspect the bottom frame of the traceback and recent commits touching that module.",
        ],
    },
    "http_5xx": {
        "suspected_root_cause": (
            "Backend service or upstream dependency returned a 5xx server error during request processing."
        ),
        "confidence_score": 0.72,
        "alternative_causes": [
            "Upstream API timeout or malformed response.",
            "Worker crash or resource exhaustion behind the reverse proxy.",
        ],
        "missing_information": [
            "Downstream service application logs matching request_id",
            "Reverse proxy upstream latency and error rate metrics",
        ],
        "verification_steps": [
            "Correlate failing request_id across gateway and upstream service logs",
            "Check upstream `/health` endpoint status",
        ],
        "recommendations": [
            "Correlate the 5xx timestamp with application exception logs.",
            "Verify upstream dependency health endpoints before restarting workers.",
        ],
    },
    "http_4xx": {
        "suspected_root_cause": (
            "Client or caller received 4xx responses (missing route/resource 404, malformed payload 400, or rate limit 429)."
        ),
        "confidence_score": 0.70,
        "alternative_causes": [
            "Route prefix mismatch after an API gateway or ingress deployment.",
            "Client hitting deprecated endpoint or exceeding rate-limit quota.",
        ],
        "missing_information": [
            "Full request path, query parameters, and client version header",
            "Recent ingress / API gateway routing config changes",
        ],
        "verification_steps": [
            "Compare requested paths against registered OpenAPI/ingress routes",
            "Check client deployment version and rate-limit counters",
        ],
        "recommendations": [
            "Compare requested URI paths against registered API routes.",
            "Check ingress rewrite rules and recent client deployments.",
        ],
    },
    "memory_cpu": {
        "suspected_root_cause": (
            "Process exhausted available memory and triggered an Out-Of-Memory failure or kernel OOM kill."
        ),
        "confidence_score": 0.81,
        "alternative_causes": [
            "Unbounded in-memory cache or large payload loaded without streaming.",
            "Container memory limit set below baseline workload demand.",
        ],
        "missing_information": [
            "Process RSS memory trend leading up to the OOM event",
            "Container memory request/limit configuration and batch payload sizes",
        ],
        "verification_steps": [
            "Review container memory metrics and OOM-killer dmesg/events",
            "Check input payload sizes processed around the crash timestamp",
        ],
        "recommendations": [
            "Inspect process memory usage and recent payload sizes/traffic spikes.",
            "Review container memory limits and chunk/stream large file processing.",
        ],
    },
    "auth_failure": {
        "suspected_root_cause": (
            "Authentication or authorization check rejected credentials, expired JWT, or invalid API key."
        ),
        "confidence_score": 0.76,
        "alternative_causes": [
            "Rotated secret/signing key not propagated to all service replicas.",
            "Clock skew causing premature JWT expiration validation failures.",
        ],
        "missing_information": [
            "Token issuer/key-id metadata (without raw tokens) and NTP clock drift",
            "Recent secret rotation or IAM policy updates",
        ],
        "verification_steps": [
            "Verify signing key version parity across replicas",
            "Check NTP clock synchronization on auth and API nodes",
        ],
        "recommendations": [
            "Verify key rotation state and clock synchronization (NTP) across nodes.",
            "Audit failed principal/client IDs without logging raw credentials.",
        ],
    },
    "network_timeout": {
        "suspected_root_cause": (
            "Outbound network request timed out or failed DNS resolution when contacting an upstream dependency."
        ),
        "confidence_score": 0.75,
        "alternative_causes": [
            "Transient packet loss, DNS resolver latency, or saturated connection pool.",
            "Downstream service stalled under high concurrency.",
        ],
        "missing_information": [
            "DNS lookup latency and TCP connect vs read duration breakdown",
            "Upstream service saturation/latency metrics",
        ],
        "verification_steps": [
            "Test DNS resolution and TCP reachability to the upstream host",
            "Inspect configured client connect/read timeout thresholds",
        ],
        "recommendations": [
            "Verify DNS resolution and TCP reachability to the upstream host.",
            "Inspect client timeout budgets and retry/backoff configuration.",
        ],
    },
    "server_unavailable": {
        "suspected_root_cause": (
            "Target backend instance or pod failed health checks and became unreachable from the load balancer."
        ),
        "confidence_score": 0.77,
        "alternative_causes": [
            "CrashLoopBackOff due to startup probe timeout or bad configuration.",
            "Rolling deployment left zero healthy upstreams.",
        ],
        "missing_information": [
            "Pod/service lifecycle events and readiness probe failure details",
            "Recent rollout or autoscaling history",
        ],
        "verification_steps": [
            "Inspect pod/service readiness probe logs and recent rollout events",
            "Check healthy target count in the load balancer pool",
        ],
        "recommendations": [
            "Inspect pod/service readiness probe logs and recent rollout history.",
            "Check upstream pool status on the load balancer.",
        ],
    },
    "config_error": {
        "suspected_root_cause": (
            "Service failed validation due to a missing or malformed environment variable or configuration file."
        ),
        "confidence_score": 0.79,
        "alternative_causes": [
            "Secret or ConfigMap mount out of sync with application schema.",
            "Syntax error introduced in recent configuration edit.",
        ],
        "missing_information": [
            "Diff of non-secret configuration keys against `.env.example`",
            "Container startup environment/ConfigMap revision",
        ],
        "verification_steps": [
            "Validate configuration schema and YAML/JSON syntax",
            "Compare required environment variable names against deployment manifest",
        ],
        "recommendations": [
            "Diff current environment keys against `.env.example` / config schema.",
            "Validate YAML/JSON configuration syntax before restarting.",
        ],
    },
}


class MockLLMProvider(LLMProvider):
    """Offline mock provider returning deterministic, Pydantic-validated outputs."""

    @property
    def model_name(self) -> str:
        return "mock-sre-analyzer-v1"

    def _mock_classification(self, prompt: str, raw_excerpt: str) -> dict[str, object]:
        text = (raw_excerpt or prompt).lower()
        if any(k in text for k in ("disk", "space left", "memory", "cpu", "throttle")):
            return {
                "category": "memory_cpu",
                "severity": "high",
                "confidence": 0.68,
                "reasoning": "Mock LLM detected resource saturation indicators (disk/memory/CPU).",
            }
        if any(k in text for k in ("socket", "upstream", "unreachable", "hang", "stalled")):
            return {
                "category": "network_timeout",
                "severity": "high",
                "confidence": 0.66,
                "reasoning": "Mock LLM detected upstream/network stall indicators.",
            }
        if any(k in text for k in ("setting", "yaml", "toml", "flag", "config")):
            return {
                "category": "config_error",
                "severity": "medium",
                "confidence": 0.67,
                "reasoning": "Mock LLM detected configuration-related error context.",
            }
        return {
            "category": "unknown",
            "severity": "medium",
            "confidence": 0.50,
            "reasoning": "Ambiguous log telemetry without deterministic failure signature.",
        }

    def _mock_rag_answer(self, context: dict[str, object]) -> dict[str, object]:
        hits = context.get("retrieved_hits") or []
        if not hits:
            return {
                "insufficient_context": True,
                "answer_summary": "No relevant documents were retrieved from the knowledge base.",
                "retrieved_facts": [],
                "ai_hypotheses": [],
                "citations": [],
            }

        facts: list[str] = []
        citations: list[dict[str, str]] = []
        for hit in hits[:3]:
            text = getattr(hit, "text", str(hit))
            first_sentence = str(text).strip().splitlines()[0][:200]
            facts.append(f"[{getattr(hit, 'document_name', 'doc')} - {getattr(hit, 'page_or_section', 'section')}] {first_sentence}")
            citations.append(
                {
                    "chunk_id": str(getattr(hit, "chunk_id", "")),
                    "document_name": str(getattr(hit, "document_name", "")),
                    "page_or_section": str(getattr(hit, "page_or_section", "")),
                }
            )
        return {
            "insufficient_context": False,
            "answer_summary": (
                f"Retrieved {len(hits)} relevant knowledge base chunk(s) addressing the query."
            ),
            "retrieved_facts": facts,
            "ai_hypotheses": [
                "Follow the cited runbook verification steps before performing any service restart."
            ],
            "citations": citations,
        }

    def _mock_recommendations(self, context: dict[str, object]) -> dict[str, object]:
        category = str(context.get("category", "unknown"))
        template = _CATEGORY_TEMPLATES.get(category, {})
        recs = list(template.get("recommendations", [
            "Inspect surrounding logs around the incident timestamp.",
            "Validate recent deployment and configuration changes.",
        ]))

        action_map = {
            "database_connection": {
                "action_type": "check_db_connection",
                "title": "Run read-only DB connectivity probe",
                "purpose": "Confirm whether the database TCP port is reachable from the app host.",
                "command_preview": "allowlist://check_db_connection --read-only",
                "risk_level": "low",
                "risks": ["Minimal read-only connection attempt"],
                "requires_approval": True,
            },
            "database_timeout": {
                "action_type": "check_db_connection",
                "title": "Inspect database lock waits (read-only)",
                "purpose": "Identify blocking transactions holding row/table locks.",
                "command_preview": "allowlist://check_db_connection --inspect-locks",
                "risk_level": "low",
                "risks": ["Low overhead metadata query"],
                "requires_approval": True,
            },
            "http_5xx": {
                "action_type": "restart_service",
                "title": "Graceful rolling restart of failing worker",
                "purpose": "Recover stuck worker processes returning 5xx after checking logs.",
                "command_preview": "allowlist://restart_service --graceful",
                "risk_level": "high",
                "risks": ["Brief capacity reduction during rolling restart", "May clear transient in-memory state"],
                "requires_approval": True,
            },
            "memory_cpu": {
                "action_type": "clear_cache",
                "title": "Flush non-critical in-memory worker cache",
                "purpose": "Relieve immediate memory pressure while investigating heap growth.",
                "command_preview": "allowlist://clear_cache --scope=worker",
                "risk_level": "medium",
                "risks": ["Temporary cache miss latency increase"],
                "requires_approval": True,
            },
            "config_error": {
                "action_type": "update_config",
                "title": "Validate and reload configuration keys",
                "purpose": "Apply missing non-secret config schema defaults.",
                "command_preview": "allowlist://update_config --validate-schema",
                "risk_level": "high",
                "risks": ["Requires worker reload; misconfiguration could fail readiness"],
                "requires_approval": True,
            },
        }
        proposed = [action_map[category]] if category in action_map else []
        return {
            "recommendations": recs,
            "diagnostic_commands": ["Check service health endpoint and recent error rate"],
            "proposed_actions": proposed,
        }

    def _mock_verification(self, context: dict[str, object]) -> dict[str, object]:
        recs = context.get("recommendations") or []
        evidence = context.get("evidence") or []
        if not recs or not evidence:
            return {
                "passed": False,
                "unsupported_claims": ["Missing log evidence or recommendations to verify."],
                "issues": ["Insufficient evidence backing recommendations."],
                "summary": "Verification flagged missing supporting evidence.",
            }
        return {
            "passed": True,
            "unsupported_claims": [],
            "issues": [],
            "summary": f"Verified {len(recs)} recommendation(s) against {len(evidence)} evidence item(s).",
        }

    def generate_structured_with_usage(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str | None = None,
        **context: object,
    ) -> tuple[T, LLMUsage]:
        start_time = time.perf_counter()

        if response_model is LLMClassificationOutput:
            payload = self._mock_classification(prompt, str(context.get("raw_excerpt", "")))
            parsed = response_model.model_validate(payload)
        elif response_model is GroundedRAGAnswer:
            payload = self._mock_rag_answer(context)
            parsed = response_model.model_validate(payload)
        elif response_model is RecommendationOutput:
            payload = self._mock_recommendations(context)
            parsed = response_model.model_validate(payload)
        elif response_model is VerificationResult:
            payload = self._mock_verification(context)
            parsed = response_model.model_validate(payload)
        else:
            category = str(context.get("category", "unknown"))
            evidence_lines = context.get("evidence_lines") or []
            if not isinstance(evidence_lines, list):
                evidence_lines = [str(evidence_lines)]

            template = _CATEGORY_TEMPLATES.get(
                category,
                {
                    "suspected_root_cause": (
                        f"Mock hypothesis for category '{category}': further log context is required to confirm root cause."
                    ),
                    "confidence_score": 0.55,
                    "alternative_causes": [
                        "Transient dependency degradation or misconfiguration.",
                        "Insufficient log lines provided around the failure window.",
                    ],
                    "missing_information": [
                        "Surrounding INFO/DEBUG logs 5 minutes before and after the error",
                        "Recent configuration or deployment changes",
                    ],
                    "verification_steps": [
                        "Collect surrounding application logs around the incident timestamp",
                        "Verify recent configuration or deployment diffs",
                    ],
                    "recommendations": [
                        "Collect surrounding INFO/DEBUG logs 5 minutes before and after the error.",
                        "Verify recent configuration or deployment changes.",
                    ],
                },
            )

            evidence = [str(line)[:240] for line in evidence_lines[:3] if str(line).strip()]
            if not evidence:
                evidence = [f"Prompt excerpt: {prompt[:160]}"]

            top_conf = float(template["confidence_score"])  # type: ignore[arg-type]
            alts = list(template["alternative_causes"])  # type: ignore[arg-type]
            ranked = [
                {
                    "rank": 1,
                    "hypothesis": template["suspected_root_cause"],
                    "confidence": top_conf,
                    "evidence": evidence,
                    "status": "hypothesis",
                }
            ]
            for idx, alt in enumerate(alts[:2], start=2):
                ranked.append(
                    {
                        "rank": idx,
                        "hypothesis": alt,
                        "confidence": round(max(0.20, top_conf - 0.18 * (idx - 1)), 2),
                        "evidence": [],
                        "status": "needs_verification",
                    }
                )

            payload = {
                "suspected_root_cause": template["suspected_root_cause"],
                "confidence_score": top_conf,
                "is_confirmed": False,
                "ranked_hypotheses": ranked,
                "supporting_evidence": evidence,
                "alternative_causes": alts,
                "missing_information": template["missing_information"],
                "verification_steps": template["verification_steps"],
                "recommendations": template["recommendations"],
            }
            parsed = response_model.model_validate(payload)

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        usage = LLMUsage(
            model_name=self.model_name,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=latency_ms,
            attempts=1,
            repaired=False,
        )
        return parsed, usage

    def stream_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **context: object,
    ) -> Iterator[str]:
        """Stream a grounded mock assistant explanation word-by-word."""
        hits = context.get("retrieved_hits") or []
        if not hits:
            text = (
                "No relevant documents were found in the uploaded knowledge base for this query."
            )
        else:
            sources = ", ".join(
                f"{getattr(h, 'document_name', 'doc')} ({getattr(h, 'page_or_section', 'section')})"
                for h in hits[:3]
            )
            first_snippet = str(getattr(hits[0], "text", "")).strip().splitlines()[0][:180]
            text = (
                f"Based on the retrieved runbooks ({sources}), here is the grounded guidance: "
                f"{first_snippet}. "
                "Follow the cited verification steps before executing any system-changing action."
            )
        words = text.split(" ")
        for idx, word in enumerate(words):
            yield word if idx == 0 else f" {word}"
