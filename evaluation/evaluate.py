"""End-to-end evaluation harness generating JSON and Markdown reports."""

import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.api.routes import get_rag_engine
from backend.database.session import build_engine, get_db, get_session_factory, init_db
from backend.llm.factory import get_llm_provider
from backend.main import app
from backend.rag.embeddings import get_embedding_provider
from backend.rag.rag_engine import RAGEngine
from backend.rag.vector_store import ChromaVectorStore
from backend.services.classifier import HybridLogClassifier
from backend.services.log_intelligence import LogIntelligenceEngine
from config.settings import get_settings
from evaluation.datasets.build_labeled_logs import generate_dataset
from evaluation.metrics.classification_metrics import (
    compute_classification_metrics,
    percentile_ms,
)
from evaluation.metrics.rag_metrics import compute_rag_retrieval_metrics

ROOT = Path(__file__).resolve().parents[1]
LABELED_LOGS_PATH = ROOT / "evaluation" / "datasets" / "labeled_logs.json"
RAG_BENCHMARK_PATH = ROOT / "evaluation" / "datasets" / "rag_benchmark.json"
KB_DIR = ROOT / "data" / "knowledge_base"
REPORTS_DIR = ROOT / "evaluation" / "reports"


def run_evaluation() -> dict[str, Any]:
    """Execute classification, RAG, groundedness/abstention, and system latency evaluations."""
    settings = get_settings()
    llm_provider = get_llm_provider(settings)
    embedder = get_embedding_provider(settings)

    if not LABELED_LOGS_PATH.is_file():
        generate_dataset()

    log_dataset = json.loads(LABELED_LOGS_PATH.read_text(encoding="utf-8"))
    rag_dataset = json.loads(RAG_BENCHMARK_PATH.read_text(encoding="utf-8"))

    # 1. Classification evaluation (test split + full dataset)
    test_samples = [s for s in log_dataset["samples"] if s["split"] == "test"]
    intel_engine = LogIntelligenceEngine(classifier=HybridLogClassifier(llm_provider=llm_provider))

    y_true_test: list[str] = []
    y_pred_test: list[str] = []
    cls_latencies: list[float] = []
    method_counts: dict[str, int] = {}

    for sample in test_samples:
        t0 = time.perf_counter()
        _, report = intel_engine.process(str(sample["raw_logs"]), source="eval")
        cls_latencies.append((time.perf_counter() - t0) * 1000.0)
        y_true_test.append(str(sample["expected_category"]))
        y_pred_test.append(report.classification.category)
        m = report.classification.method
        method_counts[m] = method_counts.get(m, 0) + 1

    cls_metrics = compute_classification_metrics(y_true_test, y_pred_test)
    cls_metrics["p50_latency_ms"] = percentile_ms(cls_latencies, 50)
    cls_metrics["p95_latency_ms"] = percentile_ms(cls_latencies, 95)
    cls_metrics["classification_methods"] = method_counts

    # 2. RAG retrieval + citation + unanswerable abstention evaluation
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp_path = Path(tmpdir)
        db_file = tmp_path / "eval.db"
        engine = build_engine(f"sqlite:///{db_file.as_posix()}")
        init_db(engine)
        SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, class_=Session)
        store = ChromaVectorStore(persist_dir=str(tmp_path / "chroma"), embedder=embedder)
        rag = RAGEngine(vector_store=store)

        with SessionLocal() as db:
            for doc_path in sorted(KB_DIR.iterdir()):
                if doc_path.suffix.lower() in {".pdf", ".txt", ".md"}:
                    rag.ingest_document(db=db, filename=doc_path.name, content=doc_path.read_bytes())

        retrieved_lists: list[list[str]] = []
        expected_lists: list[list[str]] = []
        citation_correct_count = 0
        keyword_hit_ratios: list[float] = []
        rag_latencies: list[float] = []

        for q in rag_dataset["answerable"]:
            t0 = time.perf_counter()
            hits = store.search(q["query"], top_k=3, min_score=0.05)
            ans = rag.answer_query(
                query=q["query"],
                llm_provider=llm_provider,
                top_k=3,
                min_score=0.05,
            )
            rag_latencies.append((time.perf_counter() - t0) * 1000.0)

            retrieved_lists.append([h.document_name for h in hits])
            expected_lists.append(list(q["expected_documents"]))

            cited_docs = {c.document_name for c in ans.citations}
            if cited_docs and cited_docs.issubset(set(q["expected_documents"])) and ans.dropped_unverified_citations == 0:
                citation_correct_count += 1

            combined_context = " ".join([h.text for h in hits] + ans.retrieved_facts).lower()
            expected_kws = [kw.lower() for kw in q["expected_keywords"]]
            matched_kws = sum(1 for kw in expected_kws if kw in combined_context)
            keyword_hit_ratios.append(matched_kws / len(expected_kws) if expected_kws else 0.0)

        rag_metrics = compute_rag_retrieval_metrics(retrieved_lists, expected_lists, k=3)
        rag_metrics["citation_correctness"] = round(
            citation_correct_count / len(rag_dataset["answerable"]), 4
        )
        rag_metrics["evidence_keyword_support"] = round(
            sum(keyword_hit_ratios) / len(keyword_hit_ratios), 4
        )
        rag_metrics["p50_latency_ms"] = percentile_ms(rag_latencies, 50)
        rag_metrics["p95_latency_ms"] = percentile_ms(rag_latencies, 95)

        # Unanswerable / hallucination traps (high min_score threshold checks abstention)
        abstained = 0
        hallucinated = 0
        for trap in rag_dataset["unanswerable"]:
            ans = rag.answer_query(
                query=trap["query"],
                llm_provider=llm_provider,
                top_k=3,
                min_score=0.35,
            )
            if ans.insufficient_context and not ans.citations:
                abstained += 1
            else:
                hallucinated += 1

        total_traps = len(rag_dataset["unanswerable"])
        rag_metrics["unanswerable_queries"] = total_traps
        rag_metrics["abstention_accuracy"] = round(abstained / total_traps, 4)
        rag_metrics["hallucination_rate_on_unanswerable"] = round(hallucinated / total_traps, 4)

        # 3. End-to-end API & 9-node LangGraph workflow latency
        def _override_db():
            s = SessionLocal()
            try:
                yield s
            finally:
                s.close()

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_session_factory] = lambda: SessionLocal
        app.dependency_overrides[get_rag_engine] = lambda: rag

        api_latencies: list[float] = []
        api_errors = 0
        try:
            with TestClient(app) as client:
                analyst_password = settings.auth_analyst_password or settings.auth_dev_password
                tok_resp = client.post(
                    "/api/v1/auth/login",
                    json={"username": "analyst", "password": analyst_password},
                )
                headers = {"Authorization": f"Bearer {tok_resp.json()['access_token']}"}
                for sample in test_samples[:10]:
                    t0 = time.perf_counter()
                    r = client.post(
                        "/api/v1/incidents/analyze",
                        json={"raw_logs": sample["raw_logs"], "source": "eval-api"},
                        headers=headers,
                    )
                    if r.status_code != 202:
                        api_errors += 1
                    else:
                        job_r = client.get(f"/api/v1/jobs/{r.json()['job_id']}", headers=headers)
                        if job_r.status_code != 200 or job_r.json()["status"] != "completed":
                            api_errors += 1
                    api_latencies.append((time.perf_counter() - t0) * 1000.0)
        finally:
            app.dependency_overrides.clear()
            engine.dispose()

    system_metrics = {
        "api_e2e_samples": len(api_latencies),
        "api_error_rate": round(api_errors / len(api_latencies), 4) if api_latencies else 0.0,
        "e2e_p50_latency_ms": percentile_ms(api_latencies, 50),
        "e2e_p95_latency_ms": percentile_ms(api_latencies, 95),
    }

    report_payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": {
            "llm_provider": settings.llm_provider,
            "llm_model": llm_provider.model_name,
            "embedding_provider": settings.embedding_provider,
            "is_mock_mode": settings.llm_provider == "mock" or settings.embedding_provider == "mock",
        },
        "dataset": log_dataset["metadata"],
        "rag_dataset": rag_dataset["metadata"],
        "classification": cls_metrics,
        "rag": rag_metrics,
        "system": system_metrics,
        "limitations": [
            "Results generated under MockLLMProvider / DeterministicMockEmbedder measure deterministic rule/parser/pipeline behavior and retrieval wiring—NOT live Gemini reasoning quality.",
            "Log classification dataset (110 samples: 33 dev, 77 test) is balanced across 11 categories; production traffic is class-imbalanced.",
            "RAG corpus currently contains 3 curated runbooks; Recall@K and MRR will drop as corpus distractor density scales.",
        ],
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "latest_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "latest_report.md").write_text(
        _format_markdown_report(report_payload), encoding="utf-8"
    )
    return report_payload


def _format_markdown_report(r: dict[str, Any]) -> str:
    env = r["environment"]
    cls = r["classification"]
    rag = r["rag"]
    sys_m = r["system"]
    mode_tag = (
        "Mock-Pipeline Measured (Deterministic Rules + MockLLMProvider / DeterministicMockEmbedder)"
        if env["is_mock_mode"]
        else f"Measured ({env['llm_model']} + {env['embedding_provider']})"
    )

    lines = [
        "# Evaluation Report — AI IT Support & Root Cause Analysis Agent",
        "",
        f"- **Generated At:** `{r['generated_at']}`",
        f"- **Execution Mode:** `{mode_tag}`",
        f"- **Dataset:** `{r['dataset']['total_samples']}` labeled logs (`{r['dataset']['dev_count']}` dev / `{r['dataset']['test_count']}` test)",
        f"- **Labeling Method:** {r['dataset']['labeling_method']}",
        f"- **Known Biases:** {r['dataset']['known_biases']}",
        "",
        "## 1. Classification Results (Test Split, n=77) — Measured",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {cls['accuracy']:.2%} |",
        f"| Macro Precision | {cls['macro_precision']:.2%} |",
        f"| Macro Recall | {cls['macro_recall']:.2%} |",
        f"| Macro F1 | {cls['macro_f1']:.2%} |",
        f"| Latency (p50 / p95) | {cls['p50_latency_ms']} ms / {cls['p95_latency_ms']} ms |",
        "",
        "### Per-Class Breakdown",
        "",
        "| Category | Support | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, stats in cls["per_class"].items():
        lines.append(
            f"| `{label}` | {stats['support']} | {stats['precision']:.2%} | {stats['recall']:.2%} | {stats['f1']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 2. RAG Retrieval & Groundedness — " + ("Mock-Embedder Measured" if env["is_mock_mode"] else "Measured"),
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Precision@{rag['k']} | {rag['precision_at_k']:.2%} |",
            f"| Recall@{rag['k']} | {rag['recall_at_k']:.2%} |",
            f"| MRR | {rag['mrr']:.4f} |",
            f"| Citation Correctness | {rag['citation_correctness']:.2%} |",
            f"| Evidence Keyword Support | {rag['evidence_keyword_support']:.2%} |",
            f"| Unanswerable Abstention Accuracy (n={rag['unanswerable_queries']}) | {rag['abstention_accuracy']:.2%} |",
            f"| Hallucination Rate on Unanswerable | {rag['hallucination_rate_on_unanswerable']:.2%} |",
            f"| Retrieval + Answer Latency (p50 / p95) | {rag['p50_latency_ms']} ms / {rag['p95_latency_ms']} ms |",
            "",
            "## 3. End-to-End 9-Node Workflow API Latency — Measured",
            "",
            f"- **Samples:** {sys_m['api_e2e_samples']} | **Error Rate:** {sys_m['api_error_rate']:.2%}",
            f"- **End-to-End Latency (p50 / p95):** {sys_m['e2e_p50_latency_ms']} ms / {sys_m['e2e_p95_latency_ms']} ms",
            "",
            "## 4. Limitations",
            "",
        ]
    )
    for lim in r["limitations"]:
        lines.append(f"- {lim}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    summary = run_evaluation()
    print(
        f"Evaluation complete: cls_acc={summary['classification']['accuracy']:.2%}, "
        f"macro_f1={summary['classification']['macro_f1']:.2%}, "
        f"rag_recall@3={summary['rag']['recall_at_k']:.2%}, "
        f"abstention={summary['rag']['abstention_accuracy']:.2%}"
    )
