"""
app.py — Streamlit UI for Multimodal RAG
"""

import os
import tempfile
import streamlit as st
from PIL import Image

from indexer import index_file, list_docs, clear_index, get_collection
from retriever import answer, TOP_K, GENERATE_MODEL

st.set_page_config(page_title="Multimodal RAG", page_icon="🖼️", layout="wide")
st.title("🖼️ Multimodal RAG")
st.caption("Upload PDFs, images, or text files — ask questions about any of them.")

if "messages" not in st.session_state:
    st.session_state.messages = []

SUPPORTED = ["pdf", "png", "jpg", "jpeg", "bmp", "tiff", "txt", "md"]

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("📁 Upload Files")
    uploaded = st.file_uploader(
        "Drop files here",
        accept_multiple_files=True,
        type=SUPPORTED,
    )

    if st.button("Index files", type="primary", use_container_width=True):
        if not uploaded:
            st.warning("No files selected.")
        else:
            for f in uploaded:
                ext = os.path.splitext(f.name)[1].lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(f.read())
                    tmp_path = tmp.name

                # Show image preview before indexing
                if ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
                    st.image(Image.open(tmp_path), caption=f.name, use_column_width=True)
                    st.caption("Sending to moondream vision model...")

                with st.spinner(f"Processing {f.name}..."):
                    index_file(tmp_path)
                os.unlink(tmp_path)
                st.success(f"✅ {f.name}")
            st.rerun()

    st.divider()
    st.subheader("Indexed Files")
    docs = list_docs()
    if not docs:
        st.info("Nothing indexed yet.")
    else:
        try:
            st.metric("Total chunks", get_collection().count())
        except Exception:
            pass
        for d in docs:
            icon = {"pdf_page": "📄", "image_description": "🖼️", "text": "📃"}.get(d["type"], "📁")
            st.caption(f"{icon} **{d['source']}** — {d['chunks']} chunks [{d['type']}]")

    if docs and st.button("🗑 Clear index", use_container_width=True):
        clear_index()
        st.session_state.messages = []
        st.rerun()

# ── Controls ──────────────────────────────────────────────────────────────────

top_k = st.slider("Chunks to retrieve (TOP_K)", 1, 8, TOP_K)
st.divider()

# ── Chat history ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "chunks" in msg:
            with st.expander(f"🔍 {len(msg['chunks'])} retrieved chunks"):
                for i, c in enumerate(msg["chunks"], 1):
                    bar = "█" * int(c["score"] * 20)
                    icon = "🖼️" if c["type"] == "image_description" else "📄"
                    st.markdown(
                        f"**[{i}]** {icon} `score={c['score']}` {bar}  "
                        f"**{c['source']}** page {c['page']}"
                    )
                    st.caption(c["text"][:200] + "...")

# ── Chat input ────────────────────────────────────────────────────────────────

question = st.chat_input("Ask about your documents or images...")

if question:
    if not list_docs():
        st.warning("Upload and index files first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.status("Searching...", expanded=True) as status:
            st.write(f"🔍 Searching {get_collection().count()} chunks...")
            result = answer(question, top_k=top_k)
            st.write(f"   → {len(result['chunks'])} chunks retrieved")
            st.write(f"💬 Generating answer with {GENERATE_MODEL}...")
            status.update(label="Done!", state="complete")

        st.markdown(result["answer"])

        with st.expander(f"🔍 {len(result['chunks'])} retrieved chunks"):
            for i, c in enumerate(result["chunks"], 1):
                bar  = "█" * int(c["score"] * 20)
                icon = "🖼️" if c["type"] == "image_description" else "📄"
                st.markdown(
                    f"**[{i}]** {icon} `score={c['score']}` {bar}  "
                    f"**{c['source']}** page {c['page']}"
                )
                st.caption(c["text"][:200] + "...")

    st.session_state.messages.append({
        "role":   "assistant",
        "content": result["answer"],
        "chunks":  result["chunks"],
    })
