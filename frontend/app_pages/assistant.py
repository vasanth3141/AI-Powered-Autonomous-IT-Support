"""AI Assistant chat page with SSE token streaming grounded in RAG runbooks."""

import uuid
from typing import Any

import streamlit as st
from components import api_client

st.title("AI Operations Assistant", icon=":material/smart_toy:", anchor=False)
st.caption(
    "Streams grounded answers token-by-token over SSE from retrieved knowledge base documents."
)

try:
    inc_items = api_client.fetch_incidents(limit=25).get("items", [])
except api_client.API_ERRORS:
    inc_items = []

inc_options = ["(None)"] + [i["incident_id"] for i in inc_items]
selected_ctx = st.selectbox(
    "Attach incident context (optional)",
    options=inc_options,
    format_func=lambda iid: iid
    if iid == "(None)"
    else next(
        (f"[{str(x['severity']).upper()}] {x['title']} ({iid[:8]})" for x in inc_items if x["incident_id"] == iid),
        iid,
    ),
)

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("retrieved_facts"):
            with st.status("Retrieved Runbook Facts", type="compact", state="complete"):
                for fact in msg["retrieved_facts"]:
                    st.markdown(f"- {fact}")
        st.markdown(msg["content"])
        if msg.get("citations"):
            st.caption(
                "Sources: "
                + ", ".join(f"`{c['document_name']}` ({c['page_or_section']})" for c in msg["citations"])
            )

prompt = st.chat_input(
    "Ask about an error pattern, runbook step, or attached incident",
    submit_mode="disable",
)
if prompt:
    st.session_state.chat_history.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        meta: dict[str, Any] = {}
        try:
            stream_gen = api_client.stream_assistant(
                prompt,
                incident_id=None if selected_ctx == "(None)" else selected_ctx,
                meta_out=meta,
            )
            full_text = st.write_stream(stream_gen, cursor=":primary[▍]")
            facts = meta.get("retrieved_facts", [])
            citations = meta.get("citations", [])
            if facts:
                with st.status("Retrieved Runbook Facts", type="compact", state="complete"):
                    for fact in facts:
                        st.markdown(f"- {fact}")
            if citations:
                st.caption(
                    "Sources: "
                    + ", ".join(
                        f"`{c['document_name']}` ({c['page_or_section']})" for c in citations
                    )
                )
            st.session_state.chat_history.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": str(full_text),
                    "retrieved_facts": facts,
                    "citations": citations,
                }
            )
        except api_client.API_ERRORS as exc:
            st.error(f"Streaming assistant query failed: {exc}")
