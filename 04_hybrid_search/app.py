"""
app.py — Streamlit UI for Hybrid Search RAG

Shows every retrieval stage inside the UI:
  - Chunking logs when indexing
  - Stage 1a: Vector Search results + scores
  - Stage 1b: BM25 Keyword Search results + scores
  - Stage 2:  RRF merged list + rank sources
  - Stage 3:  Reranker scores (before → after)
  - Final chunks sent to LLM
  - Answer
"""

import os
import tempfile
import streamlit as st

from loaders import load, SUPPORTED
from indexer import (
    index_document, list_documents, clear_index,
    get_collection, chunk_document, load_corpus, build_bm25_index, tokenize,
    CHUNK_SIZE, CHUNK_OVERLAP,
)
from retriever import (
    vector_search, bm25_search, reciprocal_rank_fusion,
    rerank, build_prompt, CANDIDATE_POOL, TOP_K, GENERATE_MODEL, RRF_K,
)
import ollama

st.set_page_config(page_title="Hybrid Search RAG", page_icon="🔍", layout="wide")
st.title("🔍 Hybrid Search RAG")
st.caption("Vector + BM25 + RRF + Reranking — every stage visible.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("📁 Upload & Index")

    uploaded = st.file_uploader(
        "Drop files here",
        accept_multiple_files=True,
        type=["txt", "md", "pdf", "html"],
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

                st.markdown(f"**Processing: {f.name}**")
                doc = load(tmp_path, display_name=f.name)

                if doc:
                    # Show chunking debug in UI
                    _, chunks = chunk_document(doc)
                    st.success(f"Loaded {len(doc['text']):,} chars → {len(chunks)} chunks")

                    with st.expander(f"Chunking debug — {f.name}  (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"):
                        for c in chunks:
                            st.markdown(
                                f"`chunk {c['chunk_index']+1}/{len(chunks)}` "
                                f"| **{len(c['text'])} chars**"
                            )
                            st.caption(c["text"][:120] + "...")

                    with st.spinner("Embedding + indexing..."):
                        index_document(doc)
                    st.success(f"✅ Indexed: {f.name}")
                else:
                    st.error(f"Could not load: {f.name}")

                os.unlink(tmp_path)
            st.rerun()

    st.divider()
    st.subheader("Indexed Documents")
    docs = list_documents()
    if not docs:
        st.info("No documents yet.")
    else:
        try:
            total = get_collection().count()
            corpus = load_corpus()
            st.metric("ChromaDB chunks (vectors)", total)
            st.metric("BM25 corpus chunks (text)", len(corpus))
        except Exception:
            pass
        for d in docs:
            icon = {"pdf": "📄", "md": "📋", "txt": "📃", "html": "🌐"}.get(d["file_type"], "📁")
            st.caption(f"{icon} **{d['filename']}** — {d['chunk_count']} chunks")

    if docs and st.button("🗑 Clear all", use_container_width=True):
        clear_index()
        st.session_state.messages = []
        st.rerun()

# ── Query controls ────────────────────────────────────────────────────────────

col1, col2 = st.columns(2)
with col1:
    top_k = st.slider("TOP_K — final chunks sent to LLM", 1, 10, TOP_K)
with col2:
    candidate_pool = st.slider("Candidate pool (before reranking)", 5, 30, CANDIDATE_POOL)

st.divider()

# ── Chat history ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and "debug" in msg:
            d = msg["debug"]

            with st.expander("🔵 Stage 1a — Vector Search (by meaning)"):
                st.caption("ChromaDB embeds query → finds chunks with similar vectors")
                for i, c in enumerate(d["vector"][:8], 1):
                    bar = "█" * int(c["vector_score"] * 20)
                    st.markdown(f"**[{i}]** `score={c['vector_score']}` {bar} — `{c['filename']}`")
                    st.caption(c["text"][:150] + "...")

            with st.expander("🟠 Stage 1b — BM25 Keyword Search (by words)"):
                st.caption("BM25 tokenizes query → scores chunks by word frequency + rarity")
                for i, c in enumerate(d["bm25"][:8], 1):
                    st.markdown(f"**[{i}]** `score={c['bm25_score']}` — `{c['filename']}`")
                    st.caption(c["text"][:150] + "...")

            with st.expander("🟡 Stage 2 — RRF Merge"):
                st.caption(f"Formula: RRF = 1/({RRF_K}+rank_vector) + 1/({RRF_K}+rank_bm25)")
                for i, c in enumerate(d["rrf"][:8], 1):
                    v_rank = next((r+1 for r, x in enumerate(d["vector"]) if x["id"] == c["id"]), "—")
                    b_rank = next((r+1 for r, x in enumerate(d["bm25"])   if x["id"] == c["id"]), "—")
                    st.markdown(
                        f"**[{i}]** `rrf={c['rrf_score']}` "
                        f"| vector_rank=**{v_rank}** bm25_rank=**{b_rank}** "
                        f"| `{c['filename']}`"
                    )

            with st.expander("🟢 Stage 3 — Cross-Encoder Reranker (final filter)"):
                st.caption("Reads (query + chunk) together — precise relevance score per chunk")
                for i, c in enumerate(d["reranked"], 1):
                    score = c.get("rerank_score", 0)
                    color = "green" if score > 0 else "red"
                    st.markdown(
                        f"**[{i}]** :{color}[`rerank={score:.4f}`] — `{c['filename']}`"
                    )
                    st.caption(c["text"][:150] + "...")

            with st.expander(f"📋 Final {top_k} chunks sent to LLM"):
                for i, c in enumerate(d["final"], 1):
                    st.markdown(f"**[Source {i}]** `{c['filename']}` — rerank=`{c.get('rerank_score', 'N/A')}`")
                    st.text(c["text"][:300])

# ── Chat input ────────────────────────────────────────────────────────────────

question = st.chat_input("Ask a question...")

if question:
    if not list_documents():
        st.warning("No documents indexed. Upload files first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        # ── Run all stages ──
        with st.status("Running hybrid search...", expanded=True) as status:

            st.write("🔵 Stage 1a: Vector search...")
            v_results = vector_search(question, candidate_pool)
            st.write(f"   → {len(v_results)} chunks by meaning")

            st.write("🟠 Stage 1b: BM25 keyword search...")
            b_results = bm25_search(question, candidate_pool)
            st.write(f"   → {len(b_results)} chunks by keywords")

            st.write("🟡 Stage 2: RRF merging both lists...")
            merged = reciprocal_rank_fusion(v_results, b_results)[:candidate_pool]
            st.write(f"   → {len(merged)} unique candidates after merge")

            st.write(f"🟢 Stage 3: Cross-encoder reranking {len(merged)} candidates...")
            reranked = rerank(question, merged)
            final = reranked[:top_k]
            st.write(f"   → Top {top_k} selected for LLM")

            st.write(f"💬 Generating answer with {GENERATE_MODEL}...")
            prompt = build_prompt(question, final)
            try:
                response = ollama.chat(
                    model=GENERATE_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                )
                answer = response["message"]["content"]
            except Exception as e:
                answer = f"Error: {e}"

            status.update(label="Done!", state="complete")

        st.markdown(answer)

        # ── Debug panels ──
        with st.expander("🔵 Stage 1a — Vector Search (by meaning)"):
            st.caption("ChromaDB embeds query → finds chunks with similar vectors")
            for i, c in enumerate(v_results[:8], 1):
                bar = "█" * int(c["vector_score"] * 20)
                st.markdown(f"**[{i}]** `score={c['vector_score']}` {bar} — `{c['filename']}`")
                st.caption(c["text"][:150] + "...")

        with st.expander("🟠 Stage 1b — BM25 Keyword Search (by words)"):
            st.caption("BM25 tokenizes query → scores chunks by word frequency + rarity")
            for i, c in enumerate(b_results[:8], 1):
                st.markdown(f"**[{i}]** `score={c['bm25_score']}` — `{c['filename']}`")
                st.caption(c["text"][:150] + "...")

        with st.expander("🟡 Stage 2 — RRF Merge"):
            st.caption(f"Formula: RRF = 1/({RRF_K}+rank_vector) + 1/({RRF_K}+rank_bm25)")
            for i, c in enumerate(merged[:8], 1):
                v_rank = next((r+1 for r, x in enumerate(v_results) if x["id"] == c["id"]), "—")
                b_rank = next((r+1 for r, x in enumerate(b_results) if x["id"] == c["id"]), "—")
                st.markdown(
                    f"**[{i}]** `rrf={c['rrf_score']}` "
                    f"| vector_rank=**{v_rank}** bm25_rank=**{b_rank}** "
                    f"| `{c['filename']}`"
                )

        with st.expander("🟢 Stage 3 — Cross-Encoder Reranker (final filter)"):
            st.caption("Reads (query + chunk) together — precise relevance score per chunk")
            for i, c in enumerate(reranked, 1):
                score = c.get("rerank_score", 0)
                color = "green" if score > 0 else "red"
                st.markdown(
                    f"**[{i}]** :{color}[`rerank={score:.4f}`] — `{c['filename']}`"
                )
                st.caption(c["text"][:150] + "...")

        with st.expander(f"📋 Final {top_k} chunks sent to LLM"):
            for i, c in enumerate(final, 1):
                st.markdown(f"**[Source {i}]** `{c['filename']}` — rerank=`{c.get('rerank_score', 'N/A')}`")
                st.text(c["text"][:300])

    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "debug": {
            "vector":   v_results,
            "bm25":     b_results,
            "rrf":      merged,
            "reranked": reranked,
            "final":    final,
        },
    })
