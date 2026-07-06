"""
app.py — Streamlit UI for PDF Chat Assistant

Brings ingest.py and query.py together into an interactive UI.
Upload a PDF → ask questions → see answers with page citations.
"""

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from ingest import ingest, get_collection
from query import ask

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Chat Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("PDF Chat Assistant")
st.caption("Upload a PDF and ask questions. Answers are grounded in your document with page citations.")

# ── Session state ─────────────────────────────────────────────────────────────
# Streamlit reruns the whole script on every interaction.
# session_state persists data across reruns (like a component's local state).
if "collection" not in st.session_state:
    st.session_state.collection = None
if "ingested_file" not in st.session_state:
    st.session_state.ingested_file = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── Sidebar: PDF Upload ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("Your Document")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file and uploaded_file.name != st.session_state.ingested_file:
        with st.spinner(f"Ingesting '{uploaded_file.name}'..."):
            # Save uploaded bytes to a temp file so PyMuPDF can read it
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            ingest(tmp_path)
            os.unlink(tmp_path)  # clean up temp file

            # Load the collection into session state
            st.session_state.collection = get_collection()
            st.session_state.ingested_file = uploaded_file.name
            st.session_state.chat_history = []  # reset chat for new doc

        st.success(f"Ready! '{uploaded_file.name}' is indexed.")

    if st.session_state.collection:
        st.info(f"Active doc: **{st.session_state.ingested_file}**")
        chunk_count = st.session_state.collection.count()
        st.caption(f"{chunk_count} chunks in vectorstore")

    st.divider()
    st.markdown("""
    **How it works:**
    1. PDF text is extracted page by page
    2. Text is split into overlapping chunks
    3. Each chunk is embedded (turned into a vector)
    4. Vectors are stored in ChromaDB
    5. Your question is embedded and matched to the closest chunks
    6. The LLM answers using only those chunks
    """)

# ── Main: Chat Interface ──────────────────────────────────────────────────────
if not st.session_state.collection:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("Sources used"):
                for i, chunk in enumerate(message["sources"], 1):
                    st.markdown(
                        f"**[{i}]** `{chunk['source']}` — Page **{chunk['page']}** "
                        f"| Similarity: `{chunk['similarity']}`"
                    )
                    st.text(chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"])
                    st.divider()

# Chat input
question = st.chat_input("Ask a question about your document...")

if question:
    # Show user message immediately
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer..."):
            result = ask(question, st.session_state.collection)

        st.markdown(result["answer"])

        with st.expander("Sources used"):
            for i, chunk in enumerate(result["sources"], 1):
                st.markdown(
                    f"**[{i}]** `{chunk['source']}` — Page **{chunk['page']}** "
                    f"| Similarity: `{chunk['similarity']}`"
                )
                st.text(chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"])
                st.divider()

        st.caption(f"Sources: {len(result['sources'])} chunks retrieved")

    # Save to history
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })
