"""Performance and evaluation metrics unit tests."""

import time

from backend.services.log_intelligence import LogIntelligenceEngine
from evaluation.metrics.classification_metrics import compute_classification_metrics
from evaluation.metrics.rag_metrics import compute_rag_retrieval_metrics


def test_log_intelligence_throughput_2000_lines() -> None:
    lines = [
        f"2026-12-07 10:00:{i % 60:02d} ERROR [orders] OperationalError: (2003, \"Can't connect to MySQL server on '10.0.2.15:3306'\")"
        for i in range(2000)
    ]
    payload = "\n".join(lines)
    engine = LogIntelligenceEngine()

    t0 = time.perf_counter()
    _, report = engine.process(payload, source="perf-test")
    elapsed = time.perf_counter() - t0

    assert report.total_entries == 2000
    assert report.unique_entries == 1
    assert report.duplicate_count == 1999
    assert elapsed < 2.0


def test_evaluation_metric_calculators() -> None:
    cls = compute_classification_metrics(
        y_true=["http_5xx", "http_5xx", "auth_failure", "unknown"],
        y_pred=["http_5xx", "http_4xx", "auth_failure", "unknown"],
    )
    assert cls["accuracy"] == 0.75
    assert cls["confusion_matrix"]["http_5xx"]["http_4xx"] == 1

    rag = compute_rag_retrieval_metrics(
        retrieved_doc_lists=[["a.md", "b.md"], ["c.md", "a.md"]],
        expected_doc_lists=[["a.md"], ["a.md"]],
        k=2,
    )
    assert rag["recall_at_k"] == 1.0
    assert rag["mrr"] == 0.75
