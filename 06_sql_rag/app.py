"""
app.py — Streamlit UI for SQL + RAG
Shows routing decision, SQL query, results, RAG chunks, and final answer.
"""

import os
import streamlit as st

from database import setup_database, get_schema, get_connection
from rag import index_docs, is_indexed
from retriever import ask

st.set_page_config(page_title="SQL + RAG", page_icon="🗄️", layout="wide")
st.title("🗄️ SQL + RAG Assistant")
st.caption("Routes questions to SQL database, policy documents, or both.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Setup")

    if st.button("Setup Database + Index Docs", type="primary", use_container_width=True):
        with st.spinner("Creating database..."):
            setup_database()
        with st.spinner("Indexing policy documents..."):
            index_docs()
        st.success("✅ Ready!")
        st.rerun()

    st.divider()
    st.subheader("Database Schema")
    try:
        conn   = get_connection()
        schema = get_schema(conn)
        conn.close()
        st.code(schema, language="sql")
    except Exception:
        st.info("Run setup first.")

    st.divider()
    st.subheader("Policy Documents")
    docs_dir = os.path.join(os.path.dirname(__file__), "docs")
    for f in sorted(os.listdir(docs_dir)):
        if f.endswith(".txt"):
            st.caption(f"📄 {f}")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Example questions ─────────────────────────────────────────────────────────

st.markdown("**Try these questions:**")
col1, col2, col3 = st.columns(3)
examples = [
    ("SQL", "How many orders were placed this month?"),
    ("SQL", "Which city has the most customers?"),
    ("SQL", "What are the top 5 best-selling products?"),
    ("SQL", "How many orders are pending?"),
    ("RAG", "What is the return policy?"),
    ("RAG", "How long does express shipping take?"),
]
for i, (label, q) in enumerate(examples):
    col = [col1, col2, col3][i % 3]
    with col:
        color = "🔵" if label == "SQL" else "🟢"
        if st.button(f"{color} {q}", use_container_width=True, key=f"ex_{i}"):
            st.session_state["prefill"] = q
            st.rerun()

st.divider()

# ── Chat history ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and "debug" in msg:
            d = msg["debug"]

            route_color = {"SQL": "🔵", "RAG": "🟢", "BOTH": "🟡"}.get(d["route"], "⚪")
            st.markdown(f"**Router decision:** {route_color} `{d['route']}`")

            if d.get("sql_result"):
                with st.expander("🔵 SQL Path — query + result"):
                    st.code(d["sql_result"]["sql"], language="sql")
                    if d["sql_result"]["rows"]:
                        import pandas as pd
                        df = pd.DataFrame(d["sql_result"]["rows"], columns=d["sql_result"]["columns"])
                        st.dataframe(df)
                    else:
                        st.info("No rows returned.")

            if d.get("rag_chunks"):
                with st.expander("🟢 RAG Path — retrieved document chunks"):
                    for i, c in enumerate(d["rag_chunks"], 1):
                        score_bar = "█" * int(c["score"] * 20)
                        st.markdown(f"**[{i}]** `score={c['score']}` {score_bar} — `{c['filename']}`")
                        st.caption(c["text"][:200] + "...")

# ── Chat input ────────────────────────────────────────────────────────────────

prefill   = st.session_state.pop("prefill", "")
question  = st.chat_input("Ask anything about the store...", key="chat_input")
question  = question or prefill

if question:
    try:
        conn = get_connection()
        conn.close()
    except Exception:
        st.error("Database not set up. Click 'Setup Database + Index Docs' in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.status("Thinking...", expanded=True) as status:
            st.write("🔀 Routing question...")
            result = ask(question)
            route  = result["route"]
            route_color = {"SQL": "🔵", "RAG": "🟢", "BOTH": "🟡"}.get(route, "⚪")
            st.write(f"   → {route_color} {route} path")

            if result.get("sql_result"):
                st.write(f"   → SQL: `{result['sql_result']['sql'][:60]}...`")
            if result.get("rag_chunks"):
                st.write(f"   → RAG: {len(result['rag_chunks'])} chunks retrieved")

            status.update(label="Done!", state="complete")

        st.markdown(f"**Router:** {route_color} `{route}`")
        st.markdown(result["answer"])

        if result.get("sql_result"):
            with st.expander("🔵 SQL Path — query + result"):
                st.code(result["sql_result"]["sql"], language="sql")
                if result["sql_result"]["rows"]:
                    import pandas as pd
                    df = pd.DataFrame(
                        result["sql_result"]["rows"],
                        columns=result["sql_result"]["columns"],
                    )
                    st.dataframe(df)
                else:
                    st.info("No rows returned.")

        if result.get("rag_chunks"):
            with st.expander("🟢 RAG Path — retrieved document chunks"):
                for i, c in enumerate(result["rag_chunks"], 1):
                    score_bar = "█" * int(c["score"] * 20)
                    st.markdown(f"**[{i}]** `score={c['score']}` {score_bar} — `{c['filename']}`")
                    st.caption(c["text"][:200] + "...")

    st.session_state.messages.append({
        "role":    "assistant",
        "content": result["answer"],
        "debug":   result,
    })
