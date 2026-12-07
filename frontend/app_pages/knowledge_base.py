"""Knowledge Base management and semantic search page."""

import pandas as pd
import streamlit as st

from components import api_client

st.title("Knowledge Base (RAG)", icon=":material/menu_book:", anchor=False)
st.caption("Upload, search, and remove `.pdf`, `.txt`, and `.md` troubleshooting runbooks synced with ChromaDB.")

can_edit = st.session_state.get("role") in {"analyst", "approver"}

col_up, col_search = st.columns([1, 1.2], gap="large")

with col_up:
    with st.container(border=True):
        st.subheader("Upload Runbook", anchor=False)
        doc_file = st.file_uploader(
            "Select PDF, TXT, or Markdown file",
            type=["pdf", "txt", "md"],
        )
        if st.button(
            "Ingest Document",
            type="primary",
            disabled=(not can_edit or doc_file is None),
            width="stretch",
        ):
            if doc_file is not None:
                try:
                    with st.spinner("Chunking and indexing document..."):
                        res = api_client.upload_knowledge_doc(doc_file.name, doc_file.getvalue())
                    st.success(
                        f"Indexed `{res['document_name']}` ({res['chunk_count']} chunks).",
                        icon=":material/check_circle:",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

    with st.container(border=True):
        st.subheader("Indexed Documents", anchor=False)
        try:
            docs = api_client.fetch_knowledge_docs().get("items", [])
        except Exception as exc:
            st.error(f"Failed to load documents: {exc}")
            docs = []

        if not docs:
            st.caption("No knowledge documents indexed yet.")
        else:
            df = pd.DataFrame(
                [
                    {
                        "Name": d["document_name"],
                        "Type": d["document_type"],
                        "Chunks": d["chunk_count"],
                        "Status": d["processing_status"],
                        "ID": d["document_id"][:8],
                    }
                    for d in docs
                ]
            )
            st.dataframe(df, hide_index=True, width="stretch", alt="List of indexed knowledge base documents")

            if can_edit:
                del_id = st.selectbox(
                    "Select document to delete",
                    options=[d["document_id"] for d in docs],
                    format_func=lambda did: next(
                        (f"{x['document_name']} ({did[:8]})" for x in docs if x["document_id"] == did),
                        did,
                    ),
                )
                if st.button("Delete Document & Vectors", icon=":material/delete:", width="stretch"):
                    api_client.delete_knowledge_doc(del_id)
                    st.rerun()

with col_search:
    with st.container(border=True):
        st.subheader("Semantic Search", anchor=False)
        query = st.text_input("Search query", placeholder="e.g., MySQL connection refused port 3306")
        doc_type = st.segmented_control(
            "Filter by file type",
            options=["all", "md", "txt", "pdf"],
            default="all",
            required=True,
        )
        if st.button("Search Knowledge Base", icon=":material/search:", width="stretch"):
            if not query.strip():
                st.warning("Enter a search query.")
            else:
                try:
                    res = api_client.search_knowledge(query, top_k=5, doc_type=doc_type)
                    hits = res.get("hits", [])
                    if not hits:
                        st.info("No matching chunks found above threshold.")
                    for hit in hits:
                        with st.container(border=True):
                            st.markdown(
                                f"**{hit['document_name']}** (`{hit['page_or_section']}`) • Score: `{hit['score']:.3f}`"
                            )
                            if hit.get("injection_flagged"):
                                st.error("Potential prompt-injection pattern flagged in this chunk.", icon=":material/gpp_maybe:")
                            st.code(hit["text"], language="text")
                except Exception as exc:
                    st.error(f"Search failed: {exc}")
