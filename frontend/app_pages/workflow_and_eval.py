"""Agent Workflow trace explorer and Evaluation Metrics view."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from components import api_client, charts

st.title("Agent Workflow & Evaluation Metrics", icon=":material/account_tree:", anchor=False)

tab_wf, tab_eval = st.tabs(["9-Node LangGraph Trace", "Evaluation Metrics"])

with tab_wf:
    try:
        items = api_client.fetch_incidents(limit=25).get("items", [])
    except api_client.API_ERRORS as exc:
        st.error(f"Failed to load incidents: {exc}")
        items = []

    if not items:
        st.info("No analyzed incidents available yet. Run an analysis in Log Analyzer.")
    else:
        chosen = st.selectbox(
            "Select incident workflow trace",
            options=[i["incident_id"] for i in items],
            format_func=lambda iid: next(
                (f"[{str(x['severity']).upper()}] {x['title']} ({iid[:8]})" for x in items if x["incident_id"] == iid),
                iid,
            ),
        )
        detail = api_client.fetch_incident_detail(chosen)
        trace = detail.get("workflow_trace", [])
        st.echarts_chart(
            charts.build_workflow_echarts_option(trace),
            height=260,
            alt="Nine-node LangGraph execution trace for the selected incident",
        )
        if trace:
            df_trace = pd.DataFrame(trace)
            st.dataframe(
                df_trace,
                hide_index=True,
                width="stretch",
                alt="Per-node latency, LLM usage, status, and summary table",
            )

with tab_eval:
    report_path = Path("evaluation/reports/latest_report.json")
    if not report_path.is_file():
        st.info(
            "No evaluation report generated yet. Run `.\\.venv\\Scripts\\python.exe -m evaluation.evaluate`.",
            title="Evaluation Report Not Found",
        )
    else:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        env = report["environment"]
        cls = report["classification"]
        rag = report["rag"]
        sys_m = report["system"]

        if env.get("is_mock_mode"):
            st.warning(
                f"Generated with `{env['llm_model']}` & `{env['embedding_provider']}` embeddings. "
                "Measures deterministic rules, retrieval wiring, and pipeline latency—not live Gemini reasoning.",
                title="Mock-Pipeline Evaluation Mode",
            )

        with st.container(horizontal=True):
            st.metric("Classification Accuracy", f"{cls['accuracy']:.1%}", border=True)
            st.metric("Macro F1", f"{cls['macro_f1']:.1%}", border=True)
            st.metric(f"RAG Recall@{rag['k']}", f"{rag['recall_at_k']:.1%}", border=True)
            st.metric("RAG MRR", f"{rag['mrr']:.3f}", border=True)
            st.metric("Abstention Accuracy", f"{rag['abstention_accuracy']:.1%}", border=True)
            st.metric("E2E p95 Latency", f"{sys_m['e2e_p95_latency_ms']} ms", border=True)

        per_class_rows = [
            {"Category": cat, **stats} for cat, stats in cls["per_class"].items()
        ]
        per_class_df = pd.DataFrame(per_class_rows)

        c_radar, c_bars = st.columns([1, 1.35], gap="medium")
        with c_radar, st.container(border=True):
            st.markdown("**Overall Benchmark Radar**")
            st.echarts_chart(
                charts.build_eval_radar_option(cls, rag),
                height=290,
                alt="Radar chart of classification accuracy, macro F1, RAG recall, MRR, and abstention",
            )
        with c_bars, st.container(border=True):
            st.markdown("**Per-Class Precision / Recall / F1**")
            st.echarts_chart(
                charts.build_eval_per_class_echarts_option(per_class_df),
                height=290,
                alt="Grouped bar chart comparing precision, recall, and F1 per error category",
            )

        st.markdown("**Per-Class Classification Breakdown (Measured on Test Split)**")
        st.dataframe(
            per_class_df,
            hide_index=True,
            width="stretch",
            alt="Per-category precision, recall, F1, and support counts",
        )

        st.markdown("**Known Limitations & Dataset Biases**")
        st.caption(report["dataset"].get("known_biases", ""))
        for lim in report.get("limitations", []):
            st.markdown(f"- {lim}")
