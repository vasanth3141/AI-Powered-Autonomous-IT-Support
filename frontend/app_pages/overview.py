"""Incident Command Center Overview page backed by live database metrics."""

import streamlit as st
from components import api_client, charts

with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Incident Command Center", icon=":material/dashboard:", anchor=False)
    if st.button("Refresh", icon=":material/refresh:", type="tertiary"):
        st.rerun()

# Filter bar
with st.container(horizontal=True, vertical_alignment="bottom"):
    window = st.segmented_control(
        "Time window",
        options=["1h", "24h", "7d", "all"],
        default="24h",
        required=True,
        key="ov_window",
    )
    sev_filter = st.segmented_control(
        "Severity",
        options=["all", "critical", "high", "medium", "low"],
        default="all",
        required=True,
        key="ov_severity",
    )
    src_placeholder = st.empty()

try:
    metrics = api_client.fetch_overview_metrics(
        window=window,
        severity=sev_filter,
        source=st.session_state.get("ov_source", "all"),
    )
    source_options = ["all"] + metrics.get("sources", [])
    selected_source = src_placeholder.selectbox(
        "Source service",
        options=source_options,
        key="ov_source",
    )
    if selected_source != st.session_state.get("ov_prev_source"):
        st.session_state.ov_prev_source = selected_source
        if selected_source != "all":
            metrics = api_client.fetch_overview_metrics(
                window=window,
                severity=sev_filter,
                source=selected_source,
            )

    incidents_resp = api_client.fetch_incidents(
        limit=50,
        severity=sev_filter,
        source=selected_source,
    )
    incidents = incidents_resp.get("items", [])
    pending_approvals = api_client.fetch_approvals(approval_status="pending")
except api_client.API_ERRORS as exc:
    st.error(f"Failed to load live dashboard telemetry: {exc}", title="API Error")
    st.stop()

# KPI row with sparklines
conf_trend = [
    round(float(i.get("confidence_score") or 0.0) * 100, 1)
    for i in reversed(incidents[:12])
] or None
with st.container(horizontal=True):
    st.metric(
        "Active Incidents",
        metrics["active_incidents"],
        border=True,
        icon=":material/warning:",
        height="stretch",
    )
    st.metric(
        "Avg Analysis Time",
        f"{metrics['avg_analysis_seconds']:.2f}s",
        border=True,
        icon=":material/timer:",
        height="stretch",
    )
    st.metric(
        "Pending Approvals",
        metrics["pending_approvals"],
        border=True,
        icon=":material/approval:",
        height="stretch",
    )
    st.metric(
        "Avg Confidence",
        f"{metrics['avg_confidence']:.0%}",
        border=True,
        icon=":material/psychology:",
        chart_data=conf_trend,
        chart_type="area",
        height="stretch",
    )
    st.metric(
        "Verified Rate",
        f"{metrics['verified_recommendation_rate']:.0%}",
        border=True,
        icon=":material/verified:",
        height="stretch",
    )

# AI Hypothesis Banner
banner = metrics.get("top_hypothesis")
if banner:
    with st.container(border=True):
        b_col1, b_col2 = st.columns([5, 1], vertical_alignment="center")
        with b_col1:
            st.info(
                f"**[{str(banner['severity']).upper()} • {banner['category']}]** "
                f"{banner['suspected_root_cause']}\n\n"
                f"Confidence: `{banner['confidence_score']:.0%}` • "
                f"Supporting evidence items: `{banner['evidence_count']}` • "
                f"Incident: `{banner['incident_id'][:8]}`",
                title="AI Root-Cause Hypothesis (Unverified)",
                icon=":material/auto_awesome:",
            )
        with b_col2:
            if st.button("Investigate", type="primary", icon=":material/search:", width="stretch"):
                st.session_state.selected_incident_id = banner["incident_id"]
                st.switch_page("app_pages/incidents.py")
else:
    st.info(
        "No incidents recorded in the selected window yet. Submit logs in Log Analyzer to populate live metrics.",
        title="No Active Incidents",
    )

# Three-column Command Center body
col_board, col_graph, col_approvals = st.columns([1.2, 1.4, 1.1], gap="medium")

with col_board, st.container(border=True):
    st.subheader("Incident Board", anchor=False)
    awaiting = [i for i in incidents if i["status"] == "awaiting_approval"]
    analyzing = [i for i in incidents if i["status"] in {"open", "analyzing", "analyzed", "action_rejected"}]
    resolved = [i for i in incidents if i["status"] in {"resolved", "closed"}]

    for group_label, group_items in (
        ("Awaiting Approval", awaiting),
        ("Analyzed / Open", analyzing),
        ("Resolved / Closed", resolved),
    ):
        st.markdown(f"**{group_label} ({len(group_items)})**")
        if not group_items:
            st.caption("None")
        for item in group_items[:4]:
            with st.container(border=True):
                st.markdown(
                    f"**[{str(item['severity']).upper()}]** {item['title'][:55]}"
                )
                st.caption(
                    f"`{item['incident_id'][:8]}` • {item['category']} • {item['source']}"
                )
                if st.button(
                    "Inspect",
                    key=f"ov_ins_{item['incident_id']}",
                    width="stretch",
                ):
                    st.session_state.selected_incident_id = item["incident_id"]
                    st.switch_page("app_pages/incidents.py")

with col_graph:
    with st.container(border=True):
        st.subheader("Agent Workflow Graph", anchor=False)
        latest_trace: list[dict] = []
        if incidents:
            try:
                latest_detail = api_client.fetch_incident_detail(incidents[0]["incident_id"])
                latest_trace = latest_detail.get("workflow_trace", [])
                st.caption(f"Latest trace: `{incidents[0]['incident_id'][:8]}` ({incidents[0]['category']})")
            except api_client.API_ERRORS:
                latest_trace = []
        st.echarts_chart(
            charts.build_workflow_echarts_option(latest_trace),
            height=245,
            alt="Nine-node LangGraph workflow execution status from input validation to persistence",
        )

    c_sev, c_cat = st.columns(2)
    with c_sev, st.container(border=True):
        st.markdown("**By Severity**")
        st.echarts_chart(
            charts.build_severity_donut_option(metrics.get("severity_counts", {})),
            height=245,
            alt="Incident counts grouped by severity",
        )
    with c_cat, st.container(border=True):
        st.markdown("**By Category**")
        st.echarts_chart(
            charts.build_category_bar_echarts_option(metrics.get("category_counts", {})),
            height=245,
            alt="Incident counts grouped by category",
        )

    with st.container(border=True):
        st.markdown("**RCA Confidence & Verification Quality**")
        st.echarts_chart(
            charts.build_confidence_gauge_option(
                float(metrics.get("avg_confidence", 0.0)),
                float(metrics.get("verified_recommendation_rate", 0.0)),
            ),
            height=215,
            alt="Average root cause confidence and verified recommendation rate gauges",
        )

with col_approvals, st.container(border=True):
    st.subheader("Approval Queue", anchor=False)
    st.caption("System-changing actions require `approver` role sign-off.")
    is_approver = st.session_state.get("role") == "approver"

    if not pending_approvals:
        st.success("No pending approvals.", icon=":material/check_circle:")
    else:
        for act in pending_approvals[:6]:
            with st.container(border=True):
                st.markdown(f"**{act['proposed_action']}**")
                st.caption(
                    f"Type: `{act['action_type']}` • Risk: `{str(act['risk_level']).upper()}` • "
                    f"Incident: `{act['incident_id'][:8]}`"
                )
                st.code(act["command_preview"], language="text")
                if not is_approver:
                    st.caption("Sign in as `approver` to approve or reject.")
                else:
                    b1, b2 = st.columns(2)
                    if b1.button(
                        "Approve",
                        key=f"ov_app_{act['action_id']}",
                        type="primary",
                        width="stretch",
                    ):
                        api_client.decide_action(act["action_id"], "approve", "Approved from Command Center")
                        st.rerun()
                    if b2.button(
                        "Reject",
                        key=f"ov_rej_{act['action_id']}",
                        width="stretch",
                    ):
                        api_client.decide_action(act["action_id"], "reject", "Rejected from Command Center")
                        st.rerun()
