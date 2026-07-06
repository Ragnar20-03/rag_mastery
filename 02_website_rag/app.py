"""
app.py — Streamlit UI for Website RAG

Sidebar: index URLs (single page or crawl)
Main area: chat interface with source citations
"""

import streamlit as st
from scraper import scrape, crawl
from indexer import index_pages, clear_index, get_collection
from retriever import ask

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Website RAG",
    page_icon="🌐",
    layout="wide",
)

st.title("🌐 Website RAG")
st.caption("Index any website and ask questions about it.")

# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar — Indexing controls ───────────────────────────────────────────────

with st.sidebar:
    st.header("Index a Website")

    url = st.text_input("URL", placeholder="https://docs.python.org/3/tutorial/")

    crawl_mode = st.checkbox("Crawl mode (follow links)")
    max_pages = st.slider("Max pages", min_value=1, max_value=50, value=10,
                          disabled=not crawl_mode)

    col1, col2 = st.columns(2)

    with col1:
        index_btn = st.button("Index", type="primary", use_container_width=True)

    with col2:
        clear_btn = st.button("Clear Index", use_container_width=True)

    # ── Collection stats ──────────────────────────────────────────────────────
    st.divider()
    try:
        collection = get_collection()
        count = collection.count()
        if count > 0:
            st.metric("Chunks indexed", count)

            # Show unique URLs in the index
            result = collection.get(include=["metadatas"])
            urls = list({m["url"] for m in result["metadatas"]})
            with st.expander(f"{len(urls)} page(s) indexed"):
                for u in urls:
                    st.caption(u)
        else:
            st.info("No content indexed yet.")
    except Exception:
        st.info("No content indexed yet.")

    # ── Handle Index button ───────────────────────────────────────────────────
    if index_btn:
        if not url.strip():
            st.error("Please enter a URL.")
        else:
            with st.spinner("Scraping..." if not crawl_mode else "Crawling..."):
                if crawl_mode:
                    pages = crawl(url.strip(), max_pages=max_pages)
                else:
                    page = scrape(url.strip())
                    pages = [page] if page else []

            if not pages:
                st.error("Could not scrape that URL. Check it's publicly accessible.")
            else:
                with st.spinner(f"Embedding {len(pages)} page(s)..."):
                    index_pages(pages)
                st.success(f"Indexed {len(pages)} page(s).")
                st.rerun()

    # ── Handle Clear button ───────────────────────────────────────────────────
    if clear_btn:
        clear_index()
        st.session_state.messages = []
        st.success("Index cleared.")
        st.rerun()

# ── Main — Chat interface ─────────────────────────────────────────────────────

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    title = s["title"] if s["title"] else s["url"]
                    st.markdown(f"**{title}** — relevance: `{s['score']:.2f}`")
                    st.caption(s["url"])

# Chat input
question = st.chat_input("Ask a question about the indexed content...")

if question:
    # Check index has content
    try:
        collection = get_collection()
        if collection.count() == 0:
            st.warning("Index is empty. Add a URL in the sidebar first.")
            st.stop()
    except Exception:
        st.warning("Index is empty. Add a URL in the sidebar first.")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = ask(question)
                answer = result["answer"]
                sources = result["sources"]
            except Exception as e:
                answer = f"Error: {e}"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("Sources"):
                for s in sources:
                    title = s["title"] if s["title"] else s["url"]
                    st.markdown(f"**{title}** — relevance: `{s['score']:.2f}`")
                    st.caption(s["url"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
