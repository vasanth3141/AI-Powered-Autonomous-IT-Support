"""Log Analyzer page for submitting pasted logs or uploading log files."""

import streamlit as st

from components import api_client

SAMPLE_LOGS: dict[str, str] = {
    "MySQL Connection Refused": (
        "2026-12-07 10:14:22 ERROR [orders-api] OperationalError: (2003, \"Can't connect to MySQL server on '10.0.2.15:3306' (111 Connection refused)\")\n"
        "2026-12-07 10:14:23 ERROR [orders-api] OperationalError: (2003, \"Can't connect to MySQL server on '10.0.2.15:3306' (111 Connection refused)\")\n"
        "2026-12-07 10:14:24 CRITICAL [orders-api] Database health check failed after 3 retries"
    ),
    "HTTP 500 (JSON Logs)": (
        '{"timestamp":"2026-12-07T10:18:01Z","level":"ERROR","service":"api-gateway","message":"POST /api/v1/checkout failed","status":500}\n'
        '{"timestamp":"2026-12-07T10:18:02Z","level":"WARNING","service":"api-gateway","message":"Upstream payment-svc returned 502 Bad Gateway","status":502}'
    ),
    "Python ImportError Traceback": (
        "2026-12-07 10:22:10 CRITICAL [worker] Traceback (most recent call last):\n"
        '  File "/app/worker.py", line 4, in <module>\n'
        "    import non_existent_module\n"
        "ModuleNotFoundError: No module named 'non_existent_module'"
    ),
    "Auth Failure (With Redacted Secret Demo)": (
        "2026-12-07 10:30:01 WARNING [auth-svc] Login failed for alice.ops@example.com Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.sig123\n"
        "2026-12-07 10:30:02 ERROR [auth-svc] HTTP 401 Unauthorized: JWT signature has expired"
    ),
}

st.title("Log Analyzer", icon=":material/terminal:", anchor=False)
st.caption("Submit raw logs or upload `.log` / `.txt` / `.json` files to run the 9-node analysis pipeline.")

can_submit = st.session_state.get("role") in {"analyst", "approver"}
if not can_submit:
    st.warning(
        "Read-only `viewer` role cannot submit new analyses. Sign in as `analyst` or `approver`.",
        title="Insufficient Role",
    )

col_in, col_out = st.columns([1, 1.15], gap="large")

with col_in:
    with st.container(border=True):
        sample_choice = st.selectbox(
            "Sample log preset",
            options=["(Custom input)"] + list(SAMPLE_LOGS.keys()),
        )
        default_text = SAMPLE_LOGS.get(sample_choice, "")

        uploaded_file = st.file_uploader(
            "Upload log file",
            type=["log", "txt", "json"],
        )
        source = st.text_input("Source service", value="manual")
        title = st.text_input("Incident title (optional)", value="")
        raw_logs = st.text_area("Raw log text", value=default_text, height=240)

        b1, b2 = st.columns(2)
        if b1.button(
            "Analyze Pasted Logs",
            type="primary",
            disabled=(not can_submit),
            width="stretch",
        ):
            if not raw_logs.strip():
                st.warning("Provide log text before analyzing.")
            else:
                try:
                    with st.spinner("Running 9-node LangGraph workflow..."):
                        res = api_client.submit_log_analysis(
                            raw_logs, source=source or "manual", title=title or None
                        )
                    st.session_state["analyzer_result"] = res
                    st.session_state["selected_incident_id"] = res["incident_id"]
                    st.rerun()
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

        if b2.button(
            "Analyze Uploaded File",
            disabled=(not can_submit or uploaded_file is None),
            width="stretch",
        ):
            if uploaded_file is not None:
                try:
                    with st.spinner("Uploading and analyzing file..."):
                        res = api_client.upload_log_file(
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            source=source or uploaded_file.name,
                        )
                    st.session_state["analyzer_result"] = res
                    st.session_state["selected_incident_id"] = res["incident_id"]
                    st.rerun()
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

with col_out:
    result = st.session_state.get("analyzer_result")
    if not result:
        st.info("Run an analysis to inspect classification, patterns, hypotheses, and citations.")
    else:
        with st.container(border=True):
            with st.container(horizontal=True):
                st.metric("Category", result["category"], border=True)
                st.metric("Severity", str(result["severity"]).upper(), border=True)
                st.metric("Confidence", f"{result['analysis']['confidence_score']:.0%}", border=True)
                st.metric("Redacted", str(result.get("redaction_count", 0)), border=True)

            st.caption(
                f"Incident ID: `{result['incident_id']}` • Parser: `{result.get('parser_used')}` • "
                f"Classifier: `{result.get('classification_method')}` • "
                f"Verification: `{result.get('verification_status')}`"
            )
            st.warning(
                result["analysis"]["suspected_root_cause"],
                title="Top Unverified Hypothesis",
            )

            if result["analysis"].get("ranked_hypotheses"):
                st.markdown("**Ranked Hypotheses**")
                for hyp in result["analysis"]["ranked_hypotheses"]:
                    st.markdown(
                        f"- **#{hyp['rank']}** ({hyp['confidence']:.0%}, `{hyp['status']}`): {hyp['hypothesis']}"
                    )

            if result.get("top_patterns"):
                st.markdown("**Top Recurring Patterns**")
                for pat in result["top_patterns"][:5]:
                    st.markdown(f"- `{pat['count']}x` [{str(pat['severity']).upper()}] `{pat['pattern']}`")

            if result.get("rag_citations"):
                st.markdown("**Runbook Citations**")
                for cit in result["rag_citations"]:
                    st.markdown(f"- `{cit['document_name']}` ({cit['page_or_section']})")

            if st.button("Open Full Incident & Root Cause View", icon=":material/open_in_new:", width="stretch"):
                st.session_state["selected_incident_id"] = result["incident_id"]
                st.switch_page("app_pages/incidents.py")
