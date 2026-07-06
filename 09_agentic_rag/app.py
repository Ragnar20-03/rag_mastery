"""
app.py — Streamlit UI for Agentic RAG.
Shows the full Thought/Action/Observation chain for every question.
"""

import streamlit as st
import io
import contextlib

from database import setup
from tools import index_docs
from agent import run

st.set_page_config(page_title="Agentic RAG", page_icon="🤖", layout="wide")
st.title("🤖 Agentic RAG")
st.caption("ReAct agent — thinks, picks tools, loops until it has the answer.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "ready" not in st.session_state:
    st.session_state.ready = False

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Setup")
    if st.button("Setup DB + Index Docs", type="primary", use_container_width=True):
        with st.spinner("Setting up..."):
            setup()
            index_docs()
        st.session_state.ready = True
        st.success("✅ Ready!")

    st.divider()
    st.subheader("Available Tools")
    st.markdown("🔍 **search_docs** — policy documents (RAG)")
    st.markdown("🗄️ **run_sql** — store database (Text-to-SQL)")
    st.markdown("📋 **get_schema** — view DB structure")

    st.divider()
    st.subheader("Try these questions")
    examples = [
        "How many orders did Alice place?",
        "What is the return policy?",
        "How many orders were placed this month and what is the express shipping cost?",
        "Which city has the most customers?",
        "What is the most expensive product and how long does shipping take?",
    ]
    for q in examples:
        if st.button(q, use_container_width=True, key=q):
            st.session_state["prefill"] = q
            st.rerun()

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Chat history ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "agent_log" in msg:
            with st.expander("🧠 Agent reasoning — Thought / Action / Observation"):
                st.code(msg["agent_log"], language="text")

# ── Chat input ────────────────────────────────────────────────────────────────

prefill  = st.session_state.pop("prefill", "")
question = st.chat_input("Ask the agent anything...") or prefill

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.status("Agent thinking...", expanded=True) as status:
            st.write("🧠 Running ReAct loop...")

            # Capture terminal output — our manual loop prints every step
            log_buffer = io.StringIO()
            with contextlib.redirect_stdout(log_buffer):
                answer = run(question)

            agent_log = log_buffer.getvalue()
            status.update(label="Done!", state="complete")

        st.markdown(answer)

        if agent_log.strip():
            with st.expander("🧠 Agent reasoning — Thought / Action / Observation"):
                st.code(agent_log, language="text")

    st.session_state.messages.append({
        "role":      "assistant",
        "content":   answer,
        "agent_log": agent_log,
    })
