"""
tools.py — All tools the agent can call.

Each function has @tool decorator + a docstring.
The docstring is what the LLM reads to decide WHEN to use this tool.
Your docstring = your tool's instruction manual for the LLM.

Three tools:
  search_docs  → RAG search over policy documents
  run_sql      → Text-to-SQL on the store database
  get_schema   → Returns DB schema (agent can call this if unsure what tables exist)
"""

import os
import sqlite3

import chromadb
import ollama
from langchain.tools import tool

# ── Setup ─────────────────────────────────────────────────────────────────────

EMBED_MODEL    = "nomic-embed-text"
GENERATE_MODEL = "llama3.2"
VECTORSTORE    = os.path.join(os.path.dirname(__file__), "vectorstore")
DB_PATH        = os.path.join(os.path.dirname(__file__), "store.db")


def _get_collection():
    client = chromadb.PersistentClient(path=VECTORSTORE)
    return client.get_or_create_collection(
        name="agent_docs", metadata={"hnsw:space": "cosine"}
    )


# ── Tool 1: RAG search ────────────────────────────────────────────────────────

@tool
def search_docs(query: str) -> str:
    """
    Search policy documents for information about return policy, shipping policy,
    refunds, delivery times, and general store FAQ.
    Use this ONLY when the question is about rules, procedures, or policies.
    Do NOT use this for questions about specific users, order counts, totals, or any database data.
    Input: a search query string.
    """
    # This docstring ↑ is what the LLM reads to decide when to call this tool

    print(f"\n  [TOOL] search_docs called with: '{query}'")

    vec    = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
    col    = _get_collection()
    result = col.query(
        query_embeddings=[vec],
        n_results=min(3, col.count() or 1),
        include=["documents", "metadatas", "distances"],
    )

    if not result["documents"][0]:
        return "No relevant policy documents found."

    chunks = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        score = round(1 - dist, 3)
        print(f"    score={score}  {meta.get('filename','?')}")
        chunks.append(f"[{meta.get('filename','doc')}] {doc}")

    return "\n\n".join(chunks)


# ── Tool 2: SQL query ─────────────────────────────────────────────────────────

@tool
def run_sql(question: str) -> str:
    """
    Query the store database to get actual data — counts, totals, names, dates, rankings.
    Use this when the question needs numbers or specific records from the database.
    The database has tables: users, products, orders.
    Input: a plain English question about the data.
    """
    # This docstring ↑ tells LLM: use this for data questions

    print(f"\n  [TOOL] run_sql called with: '{question}'")

    # Step 1: get schema
    conn   = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [r[0] for r in cursor.fetchall()]
    schema_parts = []
    for t in tables:
        cursor.execute(f"PRAGMA table_info({t})")
        cols = cursor.fetchall()
        schema_parts.append(f"Table: {t}\n" + "\n".join(f"  {c[1]} ({c[2]})" for c in cols))
    schema = "\n\n".join(schema_parts)

    # Step 2: LLM generates SQL from schema + question
    prompt = f"""You are an expert SQLite SQL writer.
Write a single SQL SELECT query to answer the question.
Return ONLY the raw SQL query, no explanation, no backticks.

SCHEMA:
{schema}

Question: {question}
SQL:"""

    response = ollama.chat(
        model=GENERATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    sql = response["message"]["content"].strip()
    sql = sql.replace("```sql", "").replace("```", "").strip()

    print(f"    Generated SQL: {sql}")

    # Step 3: safety check + execute
    if not sql.upper().startswith("SELECT"):
        return "Safety block: only SELECT queries allowed."

    try:
        cursor.execute(sql)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows    = cursor.fetchall()
        conn.close()

        if not rows:
            return "Query returned no results."

        # Format as readable table
        if len(rows) == 1 and len(columns) == 1:
            result = f"{columns[0]}: {rows[0][0]}"
        else:
            lines  = [" | ".join(columns)]
            lines += [" | ".join(str(v) for v in row) for row in rows[:15]]
            result = "\n".join(lines)

        print(f"    Result: {result[:100]}")
        return result

    except sqlite3.Error as e:
        conn.close()
        return f"SQL error: {e}"


# ── Tool 3: Get DB schema ─────────────────────────────────────────────────────

@tool
def get_schema(input: str = "") -> str:
    """
    Returns the database schema showing all tables and columns.
    Use this when you are unsure what data is available in the database
    before writing a SQL query.
    Input: anything or empty string.
    """
    print(f"\n  [TOOL] get_schema called")

    conn   = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [r[0] for r in cursor.fetchall()]
    parts  = []
    for t in tables:
        cursor.execute(f"PRAGMA table_info({t})")
        cols = cursor.fetchall()
        parts.append(f"Table: {t}\n" + "\n".join(f"  {c[1]} ({c[2]})" for c in cols))
    conn.close()
    return "\n\n".join(parts)


# ── Index docs (called once at setup) ────────────────────────────────────────

def index_docs():
    """Chunk + embed all .txt files in docs/ into ChromaDB."""
    import hashlib
    from pathlib import Path

    docs_dir   = os.path.join(os.path.dirname(__file__), "docs")
    collection = _get_collection()

    print("Indexing policy documents...")
    for filepath in Path(docs_dir).glob("*.txt"):
        text   = filepath.read_text()
        chunks = [text[i:i+500] for i in range(0, len(text), 400)]
        for idx, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            cid = hashlib.sha256(f"{filepath.name}:{idx}".encode()).hexdigest()[:20]
            vec = ollama.embeddings(model=EMBED_MODEL, prompt=chunk)["embedding"]
            collection.upsert(
                ids=[cid], embeddings=[vec], documents=[chunk],
                metadatas=[{"filename": filepath.name, "chunk": idx}],
            )
        print(f"  ✅ {filepath.name} — {len(chunks)} chunks")
    print(f"Total chunks: {collection.count()}")
