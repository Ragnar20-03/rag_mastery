"""
app.py — Streamlit UI for Multi-Document Knowledge Base

Upload any mix of PDF, DOCX, PPTX, MD, TXT, HTML files.
Ask questions across all of them, or filter to one file type.
"""

import os
import tempfile
import streamlit as st

from loaders import load, SUPPORTED
from indexer import index_document, list_documents, delete_document, clear_index, get_collection
from retriever import ask

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="Multi-Doc KB", page_icon="📚", layout="wide")
st.title("📚 Multi-Document Knowledge Base")
st.caption("Upload any mix of PDF, DOCX, PPTX, Markdown, TXT, or HTML files and ask questions.")

# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Upload Documents")

    uploaded_files = st.file_uploader(
        "Drag and drop files here",
        accept_multiple_files=True,
        type=["pdf", "docx", "pptx", "md", "txt", "html", "htm"],
    )

    if st.button("Index uploaded files", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("No files selected.")
        else:
            for uploaded in uploaded_files:
                ext = os.path.splitext(uploaded.name)[1].lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name

                with st.spinner(f"Processing {uploaded.name}..."):
                    doc = load(tmp_path, display_name=uploaded.name)
                    if doc:
                        index_document(doc)
                        st.success(f"Indexed: {uploaded.name}")
                    else:
                        st.error(f"Could not load: {uploaded.name}")

                os.unlink(tmp_path)
            st.rerun()

    st.divider()

    # ── Indexed documents ─────────────────────────────────────────────────────
    st.subheader("Indexed Documents")

    docs = list_documents()
    if not docs:
        st.info("No documents indexed yet.")
    else:
        try:
            total_chunks = get_collection().count()
            st.metric("Total chunks in index", total_chunks)
        except Exception:
            pass

        for doc in docs:
            col1, col2 = st.columns([4, 1])
            with col1:
                icon = {"pdf": "📄", "docx": "📝", "pptx": "📊",
                        "md": "📋", "txt": "📃", "html": "🌐"}.get(doc["file_type"], "📁")
                st.caption(f"{icon} **{doc['filename']}**  ({doc['chunk_count']} chunks)")
            with col2:
                if st.button("🗑", key=f"del_{doc['doc_id']}", help="Delete this document"):
                    delete_document(doc["doc_id"])
                    st.rerun()

    if docs and st.button("Clear all", use_container_width=True):
        clear_index()
        st.session_state.messages = []
        st.rerun()

# ── Main — Chat ───────────────────────────────────────────────────────────────

# Query controls
col1, col2 = st.columns([2, 1])
with col1:
    file_type_filter = st.selectbox(
        "Filter by file type (optional)",
        options=["All documents", "pdf", "docx", "pptx", "md", "txt", "html"],
    )
with col2:
    top_k = st.slider("Chunks to retrieve (TOP_K)", min_value=1, max_value=15, value=5)

st.caption(
    f"Searching across **all documents**" if file_type_filter == "All documents"
    else f"Searching only **{file_type_filter.upper()}** files"
)

st.divider()

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources & relevance scores"):
                for s in msg["sources"]:
                    icon = {"pdf": "📄", "docx": "📝", "pptx": "📊",
                            "md": "📋", "txt": "📃", "html": "🌐"}.get(s["file_type"], "📁")
                    st.markdown(f"{icon} **{s['filename']}** — score: `{s['score']:.2f}`")

# Chat input
question = st.chat_input("Ask a question across your documents...")

if question:
    docs_check = list_documents()
    if not docs_check:
        st.warning("No documents indexed. Upload files in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and generating..."):
            try:
                ftype = None if file_type_filter == "All documents" else file_type_filter
                result = ask(question, top_k=top_k, file_type=ftype)
                answer = result["answer"]
                sources = result["sources"]
            except Exception as e:
                answer = f"Error: {e}"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("Sources & relevance scores"):
                for s in sources:
                    icon = {"pdf": "📄", "docx": "📝", "pptx": "📊",
                            "md": "📋", "txt": "📃", "html": "🌐"}.get(s["file_type"], "📁")
                    st.markdown(f"{icon} **{s['filename']}** — score: `{s['score']:.2f}`")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
