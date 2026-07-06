"""
app.py — Streamlit UI for GitHub Codebase RAG.

Shows:
  - Parse debug: every file, every chunk extracted (type, name, lines)
  - Embedding step per chunk
  - Search results with scores, file paths, line numbers
  - Final answer with code citations
"""

import os
import tempfile
import shutil
import streamlit as st

from parser import parse_directory
from indexer import index_directory, clone_and_index, list_files, clear_index, get_collection
from retriever import search, build_prompt, TOP_K, GENERATE_MODEL
import ollama

st.set_page_config(page_title="Codebase RAG", page_icon="🧠", layout="wide")
st.title("🧠 GitHub Codebase RAG")
st.caption("AST-based code chunking → vector search → code-aware answers")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar: index a repo/folder ─────────────────────────────────────────────

with st.sidebar:
    st.header("📂 Index a Codebase")

    st.caption("Upload all files from a folder, or use the sample repo below.")

    uploaded_files = st.file_uploader(
        "Upload code files",
        accept_multiple_files=True,
    )

    st.divider()
    st.markdown("**Or paste a GitHub URL**")
    github_url = st.text_input(
        "GitHub repo URL",
        placeholder="https://github.com/user/repo",
        label_visibility="collapsed",
    )
    if st.button("Clone & Index from GitHub", use_container_width=True):
        if not github_url.strip():
            st.warning("Paste a GitHub URL first.")
        else:
            with st.spinner(f"Cloning {github_url} ..."):
                try:
                    repo_name = clone_and_index(github_url.strip())
                    st.success(f"✅ '{repo_name}' indexed!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed: {e}")

    st.divider()
    use_sample = st.button("Use sample_repo/ (built-in)", use_container_width=True)

    if st.button("Index files", type="primary", use_container_width=True) and uploaded_files:
        tmp_dir = tempfile.mkdtemp()
        for f in uploaded_files:
            path = os.path.join(tmp_dir, f.name)
            with open(path, "wb") as out:
                out.write(f.read())

        st.markdown("**Parsing files...**")
        from parser import parse_directory
        chunks = parse_directory(tmp_dir)

        lang_counts = {}
        type_counts = {}
        for c in chunks:
            lang_counts[c["language"]] = lang_counts.get(c["language"], 0) + 1
            type_counts[c["type"]]     = type_counts.get(c["type"], 0) + 1

        st.success(f"{len(uploaded_files)} files → {len(chunks)} chunks")

        with st.expander("🔍 Parse debug — what was extracted?"):
            for lang, n in lang_counts.items():
                st.markdown(f"**{lang}**: {n} chunks")
            st.divider()
            for c in chunks:
                rel = c["file_path"].replace(tmp_dir, "")
                st.markdown(
                    f"`[{c['type']}]` **{c['name']}**  "
                    f"— `{rel}`  lines {c['start_line']}–{c['end_line']}"
                )
                st.caption(c["text"][:100].replace("\n", " ") + "...")

        with st.spinner("Embedding + storing in ChromaDB..."):
            index_directory(tmp_dir)
        shutil.rmtree(tmp_dir)
        st.success("✅ Indexed!")
        st.rerun()

    if use_sample:
        sample_dir = os.path.join(os.path.dirname(__file__), "sample_repo")
        if not os.path.isdir(sample_dir):
            st.error("sample_repo/ not found.")
        else:
            st.markdown("**Indexing sample_repo/ ...**")
            from parser import parse_directory
            chunks = parse_directory(sample_dir)

            with st.expander("🔍 Parse debug — sample_repo/"):
                for c in chunks:
                    rel = os.path.relpath(c["file_path"], sample_dir)
                    st.markdown(
                        f"`[{c['type']}]` **{c['name']}**  "
                        f"— `{rel}`  lines {c['start_line']}–{c['end_line']}"
                    )
                    st.caption(c["text"][:100].replace("\n", " ") + "...")

            with st.spinner("Embedding + storing..."):
                index_directory(sample_dir)
            st.success("✅ sample_repo/ indexed!")
            st.rerun()

    st.divider()
    st.subheader("Indexed Codebase")
    files = list_files()
    if not files:
        st.info("Nothing indexed yet.")
    else:
        try:
            st.metric("Total chunks in ChromaDB", get_collection().count())
        except Exception:
            pass
        for f in files:
            icon = {"python": "🐍", "javascript": "🟨", "typescript": "🔷",
                    "java": "☕", "go": "🐹", "rust": "🦀", "text": "📄"}.get(f["language"], "📁")
            rel = os.path.relpath(f["file_path"])
            st.caption(f"{icon} `{rel}` — {f['chunks']} chunks ({f['language']})")

    if files and st.button("🗑 Clear index", use_container_width=True):
        clear_index()
        st.session_state.messages = []
        st.rerun()

# ── Query controls ─────────────────────────────────────────────────────────────

col1, col2, col3 = st.columns(3)
with col1:
    top_k = st.slider("TOP_K (chunks to retrieve)", 1, 10, TOP_K)
with col2:
    lang_filter = st.selectbox(
        "Filter by language",
        ["(all)", "python", "javascript", "typescript", "java", "go", "rust", "text"],
    )
    lang_filter = None if lang_filter == "(all)" else lang_filter
with col3:
    type_filter = st.selectbox(
        "Filter by chunk type",
        ["(all)", "function", "method", "class", "snippet"],
    )
    type_filter = None if type_filter == "(all)" else type_filter

st.divider()

# ── Chat history ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and "debug" in msg:
            d = msg["debug"]
            with st.expander(f"🔍 Retrieved {len(d['chunks'])} chunks (click to inspect)"):
                for i, c in enumerate(d["chunks"], 1):
                    rel = os.path.relpath(c["file_path"])
                    score_bar = "█" * int(c["score"] * 20)
                    st.markdown(
                        f"**[{i}]** `score={c['score']}` {score_bar}  "
                        f"[`{c['type']}`] **{c['name']}**  "
                        f"— `{rel}` lines {c['start_line']}–{c['end_line']}"
                    )
                    st.code(c["text"], language=c["language"])

# ── Chat input ─────────────────────────────────────────────────────────────────

question = st.chat_input("Ask about the codebase...")

if question:
    if not list_files():
        st.warning("No codebase indexed. Upload files or click 'Use sample_repo/'.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.status("Searching codebase...", expanded=True) as status:
            st.write(f"🔵 Embedding question and searching ChromaDB (TOP_K={top_k})...")
            chunks = search(question, top_k=top_k, language=lang_filter, chunk_type=type_filter)
            st.write(f"   → {len(chunks)} chunks retrieved")

            st.write(f"💬 Generating answer with {GENERATE_MODEL}...")
            prompt = build_prompt(question, chunks)
            try:
                resp   = ollama.chat(
                    model=GENERATE_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                )
                answer = resp["message"]["content"]
            except Exception as e:
                answer = f"Error calling Ollama: {e}"

            status.update(label="Done!", state="complete")

        st.markdown(answer)

        # Debug panel
        with st.expander(f"🔍 Retrieved {len(chunks)} chunks (click to inspect)"):
            st.caption(
                "These are the exact code chunks sent to the LLM as context. "
                "Higher score = more semantically similar to your question."
            )
            for i, c in enumerate(chunks, 1):
                rel       = os.path.relpath(c["file_path"])
                score_bar = "█" * int(c["score"] * 20)
                st.markdown(
                    f"**[{i}]** `score={c['score']}` {score_bar}  "
                    f"[`{c['type']}`] **{c['name']}**  "
                    f"— `{rel}` lines {c['start_line']}–{c['end_line']}"
                )
                st.code(c["text"], language=c["language"])

    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "debug":   {"chunks": chunks},
    })
