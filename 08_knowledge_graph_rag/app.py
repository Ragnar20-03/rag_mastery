"""
app.py — Streamlit UI for Knowledge Graph RAG
Shows graph facts, vector chunks, and the combined answer.
"""

import os
import tempfile
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from indexer import index_file, list_docs, clear_all, get_collection
from retriever import ask, TOP_K
from graph_store import load_graph, get_stats

st.set_page_config(page_title="Knowledge Graph RAG", page_icon="🕸️", layout="wide")
st.title("🕸️ Knowledge Graph RAG")
st.caption("Hybrid: graph traversal (relationships) + vector search (text)")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_graph(G) -> str:
    """Render NetworkX graph as interactive HTML using pyvis."""
    net = Network(height="400px", width="100%", directed=True, notebook=False)
    net.toggle_physics(True)

    colors = {
        "Person": "#4A90D9", "Company": "#E67E22", "Product": "#2ECC71",
        "Place": "#9B59B6", "Technology": "#E74C3C", "Event": "#F39C12",
    }

    for node, data in G.nodes(data=True):
        ntype = data.get("type", "Unknown")
        net.add_node(node, label=node, color=colors.get(ntype, "#95A5A6"),
                     title=f"Type: {ntype}", size=20)

    for u, v, data in G.edges(data=True):
        net.add_edge(u, v, label=data.get("relationship", ""), arrows="to")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    net.save_graph(tmp.name)
    with open(tmp.name) as f:
        html = f.read()
    os.unlink(tmp.name)
    return html


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("📁 Index Documents")

    use_sample = st.button("Use sample_docs/ (built-in)", use_container_width=True)
    if use_sample:
        sample_dir = os.path.join(os.path.dirname(__file__), "sample_docs")
        for fname in sorted(os.listdir(sample_dir)):
            if fname.endswith(".txt"):
                with st.spinner(f"Indexing {fname}..."):
                    index_file(os.path.join(sample_dir, fname))
                st.success(f"✅ {fname}")
        st.rerun()

    uploaded = st.file_uploader("Or upload .txt files", type=["txt"], accept_multiple_files=True)
    if st.button("Index uploaded", type="primary", use_container_width=True) and uploaded:
        for f in uploaded:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name
            with st.spinner(f"Indexing {f.name}..."):
                index_file(tmp_path)
            os.unlink(tmp_path)
            st.success(f"✅ {f.name}")
        st.rerun()

    st.divider()
    G = load_graph()
    stats = get_stats(G)
    st.metric("Graph nodes (entities)", stats["nodes"])
    st.metric("Graph edges (relationships)", stats["edges"])
    try:
        st.metric("Vector chunks (ChromaDB)", get_collection().count())
    except Exception:
        pass

    docs = list_docs()
    if docs:
        st.subheader("Indexed files")
        for d in docs:
            st.caption(f"📄 {d}")

    if stats["nodes"] > 0 and st.button("🗑 Clear all", use_container_width=True):
        clear_all()
        st.session_state.messages = []
        st.rerun()

# ── Graph visualisation ───────────────────────────────────────────────────────

G = load_graph()
if G.number_of_nodes() > 0:
    with st.expander("🕸️ Knowledge Graph (interactive)", expanded=True):
        st.caption("Nodes = entities. Edges = relationships. Drag to explore.")
        html = render_graph(G)
        components.html(html, height=420, scrolling=False)

st.divider()
top_k = st.slider("TOP_K vector chunks", 1, 8, TOP_K)

# ── Chat history ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "debug" in msg:
            d = msg["debug"]
            if d.get("graph_facts"):
                with st.expander("🕸️ Graph facts used"):
                    st.code(d["graph_facts"])
            if d.get("chunks"):
                with st.expander(f"📄 {len(d['chunks'])} vector chunks used"):
                    for i, c in enumerate(d["chunks"], 1):
                        bar = "█" * int(c["score"] * 20)
                        st.markdown(f"**[{i}]** `score={c['score']}` {bar} — `{c['source']}`")
                        st.caption(c["text"][:150] + "...")

# ── Chat input ────────────────────────────────────────────────────────────────

st.markdown("**Try:** `Who does Emily Zhou report to?` · `What technologies does DataEngine use?` · `Who founded TechCorp?`")
question = st.chat_input("Ask about entities and their relationships...")

if question:
    if not list_docs():
        st.warning("Index documents first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.status("Retrieving...", expanded=True) as status:
            st.write("🕸️ Graph traversal — finding relationships...")
            st.write("📄 Vector search — finding relevant chunks...")
            result = ask(question, top_k=top_k)
            status.update(label="Done!", state="complete")

        st.markdown(result["answer"])

        if result.get("graph_facts"):
            with st.expander("🕸️ Graph facts used"):
                st.code(result["graph_facts"])

        if result.get("chunks"):
            with st.expander(f"📄 {len(result['chunks'])} vector chunks used"):
                for i, c in enumerate(result["chunks"], 1):
                    bar = "█" * int(c["score"] * 20)
                    st.markdown(f"**[{i}]** `score={c['score']}` {bar} — `{c['source']}`")
                    st.caption(c["text"][:150] + "...")

    st.session_state.messages.append({
        "role":    "assistant",
        "content": result["answer"],
        "debug":   result,
    })
