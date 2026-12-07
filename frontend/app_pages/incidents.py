"""Incident Management and detailed Root Cause Analysis view."""

import pandas as pd
import streamlit as st
from components import api_client, charts

st.title("Incidents & Root Cause View", icon=":material/troubleshoot:", anchor=False)

with st.container(horizontal=True, vertical_alignment="bottom"):
    status_filter = st.selectbox(
        "Status",
        options=["all", "awaiting_approval", "analyzed", "resolved", "action_rejected", "closed"],
    )
    sev_filter = st.selectbox(
        "Severity",
        options=["all", "critical", "high", "medium", "low", "info"],
    )
    cat_filter = st.text_input("Category filter (optional)", value="")

try:
    listing = api_client.fetch_incidents(
        limit=100,
        status_filter=status_filter,
        severity=sev_filter,
        category=cat_filter.strip() or None,
    )
    items = listing.get("items", [])
except api_client.API_ERRORS as exc:
    st.error(f"Failed to load incidents: {exc}")
    st.stop()

if not items:
    st.info("No incidents match the selected filters.")
    st.stop()

df = pd.DataFrame(
    [
        {
            "ID": i["incident_id"][:8],
            "Severity": str(i["severity"]).upper(),
            "Category": i["category"],
            "Status": i["status"],
            "Source": i["source"],
            "Title": i["title"],
            "Confidence": f"{i['confidence_score']:.0%}" if i.get("confidence_score") is not None else "-",
            "Created": str(i["created_at"])[:19].replace("T", " "),
        }
        for i in items
    ]
)
st.dataframe(
    df,
    hide_index=True,
    width="stretch",
    alt="Filtered list of stored IT incidents with severity, category, status, and confidence",
)

id_options = [i["incident_id"] for i in items]
default_idx = 0
if st.session_state.get("selected_incident_id") in id_options:
    default_idx = id_options.index(st.session_state["selected_incident_id"])

selected_id = st.selectbox(
    "Select incident to inspect",
    options=id_options,
    index=default_idx,
    format_func=lambda iid: next(
        (f"[{str(x['severity']).upper()}] {x['title']} ({iid[:8]})" for x in items if x["incident_id"] == iid),
        iid,
    ),
)
st.session_state.selected_incident_id = selected_id

try:
    detail = api_client.fetch_incident_detail(selected_id)
except api_client.API_ERRORS as exc:
    st.error(f"Failed to fetch incident detail: {exc}")
    st.stop()

st.divider()
with st.container(border=True):
    st.subheader(detail["title"], anchor=False)
    st.caption(
        f"ID: `{detail['incident_id']}` • Source: `{detail['source']}` • "
        f"Category: `{detail['category']}` • Verification: `{detail.get('verification_status', 'n/a')}` • "
        f"Model: `{detail.get('model_name', 'n/a')}`"
    )

    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    with c1:
        st.warning(
            detail.get("suspected_root_cause") or "No hypothesis recorded.",
            title=f"Suspected Root Cause (Confidence: {(detail.get('confidence_score') or 0):.0%})",
        )
    with c2:
        if st.session_state.get("role") in {"analyst", "approver"}:
            new_status = st.selectbox(
                "Update status",
                options=["open", "analyzing", "analyzed", "awaiting_approval", "resolved", "closed"],
                index=0,
                key=f"st_sel_{selected_id}",
            )
            if st.button("Save Status", key=f"st_btn_{selected_id}", width="stretch"):
                api_client.update_incident_status(selected_id, new_status)
                st.rerun()

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        st.markdown("**Supporting Evidence**")
        for ev in detail.get("supporting_evidence", []):
            st.code(ev, language="text")

        st.markdown("**Alternative Causes**")
        for alt in detail.get("alternative_causes", []):
            st.markdown(f"- {alt}")

    with col_right:
        st.markdown("**Recommendations**")
        for rec in detail.get("recommendations", []):
            st.markdown(f"- {rec}")

        st.markdown("**Retrieved Knowledge Citations**")
        citations = detail.get("rag_citations", [])
        if citations:
            for cit in citations:
                st.markdown(f"- `{cit.get('document_name')}` ({cit.get('page_or_section')})")
        else:
            st.caption("No knowledge base citations attached.")

    with st.expander("Redacted Original Log Payload"):
        st.code(detail["description"], language="text")

    if detail.get("workflow_trace"):
        st.markdown("**LangGraph Workflow Execution**")
        st.plotly_chart(
            charts.build_workflow_graph_figure(detail["workflow_trace"]),
            width="stretch",
            alt="Workflow node execution graph for the selected incident",
        )

    approvals = detail.get("approvals", [])
    if approvals:
        st.markdown("**Action Approvals**")
        is_approver = st.session_state.get("role") == "approver"
        for act in approvals:
            with st.container(border=True):
                st.markdown(
                    f"**{act['proposed_action']}** — Status: `{str(act['approval_status']).upper()}` "
                    f"(Risk: `{act['risk_level']}`)"
                )
                st.caption(f"Purpose: {act['purpose']} | Command: `{act['command_preview']}`")
                if act.get("execution_result"):
                    st.info(act["execution_result"], title="Execution Outcome")
                if act["approval_status"] == "pending" and is_approver:
                    b1, b2 = st.columns(2)
                    if b1.button("Approve", key=f"det_app_{act['action_id']}", type="primary", width="stretch"):
                        api_client.decide_action(act["action_id"], "approve")
                        st.rerun()
                    if b2.button("Reject", key=f"det_rej_{act['action_id']}", width="stretch"):
                        api_client.decide_action(act["action_id"], "reject")
                        st.rerun()
