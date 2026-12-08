"""Streamlit entrypoint for the AI IT Support & Root Cause Analysis Command Center."""

import streamlit as st
from components import api_client, charts, theme_ui

st.set_page_config(
    page_icon=":material/security:",
    layout="wide",
)
theme_ui.apply_active_theme()

# Initialize shared session state
if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "username" not in st.session_state:
    st.session_state.username = None
if "role" not in st.session_state:
    st.session_state.role = None
if "selected_incident_id" not in st.session_state:
    st.session_state.selected_incident_id = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

health = api_client.fetch_health()

# Sidebar authentication & system status
with st.sidebar:
    st.markdown("### Incident Command Center")
    if health:
        llm_mode = str(health.get("llm_provider", "mock")).upper()
        st.badge(f"API Online • {health.get('database', 'ok').upper()}", color="green")
        if llm_mode == "MOCK":
            st.badge("Mock LLM Mode (Offline)", color="orange")
        else:
            st.badge(f"LLM: {llm_mode}", color="blue")
    else:
        st.badge("API Offline", color="red")

    st.divider()
    if st.session_state.access_token:
        st.caption(
            f"Operator: **{st.session_state.username}** (`{st.session_state.role}`)"
        )
        if st.button("Sign out", icon=":material/logout:", width="stretch"):
            st.session_state.access_token = None
            st.session_state.username = None
            st.session_state.role = None
            st.session_state.selected_incident_id = None
            st.rerun()
    else:
        st.markdown("**Sign in (RBAC)**")
        login_user = st.selectbox(
            "Role account",
            options=["approver", "analyst", "viewer"],
            key="login_user_select",
        )
        login_pw = st.text_input(
            "Password",
            value="",
            placeholder="Enter role password",
            type="password",
            key="login_pw_input",
            help="Enter the password configured via AUTH_DEV_PASSWORD or role environment variables.",
        )
        st.caption("Sign in with your configured RBAC password.")
        if st.button("Sign in", type="primary", icon=":material/login:", width="stretch"):
            try:
                token_data = api_client.login(login_user, login_pw)
                st.session_state.access_token = token_data["access_token"]
                st.session_state.username = token_data["username"]
                st.session_state.role = token_data["role"]
                st.rerun()
            except api_client.API_ERRORS as exc:
                st.error(f"Sign-in failed: {exc}", icon=":material/error:")

    st.divider()
    st.markdown("**Theme & Appearance**")
    theme_ui.render_theme_controls(key_prefix="sidebar", compact=True)
    st.caption("Toggle Dark / Light mode in top-right **⋮ -> Settings**.")

# Define multi-page navigation using app_pages/
pages = {
    "Command Center": [
        st.Page(
            "app_pages/overview.py",
            title="Overview",
            icon=":material/dashboard:",
            help="Incident Command Center: live KPIs, top hypothesis banner, 3-column incident board, workflow graph, and pending approvals.",
        ),
        st.Page(
            "app_pages/log_analyzer.py",
            title="Log Analyzer",
            icon=":material/terminal:",
            help="Paste or upload raw logs to run the 9-node redaction, classification, RCA, and verification workflow.",
        ),
        st.Page(
            "app_pages/incidents.py",
            title="Incidents & Root Cause",
            icon=":material/troubleshoot:",
            help="Browse, filter, and inspect incidents, redacted logs, ranked hypotheses, citations, and workflow status.",
        ),
    ],
    "Intelligence & Knowledge": [
        st.Page(
            "app_pages/assistant.py",
            title="AI Assistant",
            icon=":material/smart_toy:",
            help="Ask grounded SRE questions backed by uploaded runbooks and optional incident context.",
        ),
        st.Page(
            "app_pages/knowledge_base.py",
            title="Knowledge Base",
            icon=":material/menu_book:",
            help="Upload, search, and manage PDF/TXT/MD runbooks indexed in ChromaDB.",
        ),
        st.Page(
            "app_pages/workflow_and_eval.py",
            title="Workflow & Metrics",
            icon=":material/account_tree:",
            help="Inspect the 9-node LangGraph execution trace and measured evaluation benchmarks.",
        ),
    ],
    "System": [
        st.Page(
            "app_pages/settings_audit.py",
            title="Settings & Audit",
            icon=":material/admin_panel_settings:",
            help="View system configuration, RBAC session status, and immutable audit logs.",
        ),
    ],
}

nav = st.navigation(pages, position="sidebar")

if not health:
    st.error(
        f"Backend API is unreachable at `{api_client.API_BASE_URL}`. "
        "Start it with: `.\\.venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload`",
        title="Backend Disconnected",
    )

if not st.session_state.access_token:
    hero_path = theme_ui.ASSETS_DIR / "hero_banner.svg"
    if hero_path.is_file():
        st.image(
            str(hero_path),
            width="stretch",
            alt="Autonomous IT Support and Root Cause Command Center telemetry banner",
        )

    st.title(nav.title, icon=nav.icon, anchor=False)
    st.info(
        "Sign in using the left sidebar (`approver`, `analyst`, or `viewer`) to access live incident telemetry.",
        title="Authentication Required",
        icon=":material/lock:",
    )

    with st.container(horizontal=True):
        with st.container(border=True):
            st.markdown("**:material/shield_lock: Secret Redaction & Triage**")
            st.caption("Scrubs credentials and PII before hybrid rule + Gemini classification.")
        with st.container(border=True):
            st.markdown("**:material/menu_book: Grounded Runbook RAG**")
            st.caption("Retrieves PDF/MD runbooks from ChromaDB with strict citation validation.")
        with st.container(border=True):
            st.markdown("**:material/approval: RBAC Approval Gate**")
            st.caption("Pauses remediation at LangGraph checkpoints until approver sign-off.")

    with st.container(border=True):
        st.subheader("9-Node LangGraph Execution Pipeline (Preview)", anchor=False)
        st.caption("Interactive workflow graph showing log parsing, RCA, RAG grounding, verification, and approval.")
        st.echarts_chart(
            charts.build_workflow_echarts_option(preview_mode=True),
            height=245,
            alt="Preview of the nine-node LangGraph incident analysis and approval pipeline",
        )
    st.stop()

nav.run()
