"""Settings, RBAC identity, and persistent Audit Log viewer."""

import pandas as pd
import streamlit as st
from components import api_client, theme_ui

st.title("Settings & Audit Log", icon=":material/admin_panel_settings:", anchor=False)

with st.container(border=True):
    st.subheader("Appearance & Themes", icon=":material/palette:", anchor=False)
    t_col1, t_col2 = st.columns([1.2, 1], vertical_alignment="center")
    with t_col1:
        active_preset = theme_ui.render_theme_controls(key_prefix="settings", compact=False)
    with t_col2:
        info = theme_ui.THEME_PRESETS[active_preset]
        st.markdown(
            f"**Active Preset:** `{active_preset}`  \n"
            f"**Palette Swatches:** :blue-badge[`{info['accent']}`] :green-badge[`{info['secondary']}`]"
        )
        st.caption("For Light / Dark / System mode, open **⋮ -> Settings -> Choose app theme** at the top right.")

health = api_client.fetch_health() or {}
with st.container(border=True):
    st.subheader("Runtime Configuration", anchor=False)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("API Endpoint", api_client.API_BASE_URL, border=True)
    c2.metric("Environment", health.get("environment", "unknown"), border=True)
    c3.metric("LLM Provider", health.get("llm_provider", "unknown"), border=True)
    c4.metric("Active Role", st.session_state.get("role", "none"), border=True)

st.divider()
st.subheader("Immutable Audit Log", anchor=False)
if st.session_state.get("role") not in {"analyst", "approver"}:
    st.info("Audit logs require `analyst` or `approver` role.")
else:
    try:
        audit_data = api_client.fetch_audit_logs(limit=50)
        rows = audit_data.get("items", [])
        if not rows:
            st.caption("No audit events recorded yet.")
        else:
            df = pd.DataFrame(
                [
                    {
                        "When": str(r["when"])[:19].replace("T", " "),
                        "Who": r["who"],
                        "What": r["what"],
                        "Outcome": r["outcome"],
                        "Details": r.get("details") or "",
                    }
                    for r in rows
                ]
            )
            st.dataframe(
                df,
                hide_index=True,
                width="stretch",
                alt="Persistent audit log events for auth, uploads, status changes, and approvals",
            )
    except api_client.API_ERRORS as exc:
        st.error(f"Failed to load audit logs: {exc}")
