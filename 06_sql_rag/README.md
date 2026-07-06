# Project 06 — SQL + RAG (Hybrid Structured + Unstructured)

Answers questions about both database records and policy documents in one system. Routes each question to the right retrieval strategy automatically.

## What it does

Ask "how many orders did we get last month?" → it writes SQL, runs it, returns the real number from the database. Ask "what is our return policy?" → it searches policy documents. Ask "show me orders from customers in California and explain our shipping policy" → it does both and combines the answers.

## The Core Problem This Solves

Standard RAG only works on unstructured text. But real enterprise data lives in two places: databases (structured, exact numbers) and documents (unstructured, policies and procedures). You need both retrieval strategies in one system.

## Core Concepts

**Text-to-SQL** — LLM receives the full database schema and the user question, generates a SQL SELECT statement, we execute it on SQLite, format the rows, return as context.

**Schema injection** — before the LLM can write SQL, it needs to know what tables and columns exist. `PRAGMA table_info(tablename)` extracts this automatically from SQLite. The schema is injected into every SQL-generation prompt.

**Safety check** — only `SELECT` statements are executed. Any `INSERT`, `UPDATE`, `DELETE`, `DROP` is blocked before running.

**Router** — LLM first classifies the question as:
- `SQL` — needs database data (counts, totals, specific records)
- `RAG` — needs policy/procedure documents
- `BOTH` — needs both

**Hybrid answer** — when `BOTH`, the system runs SQL retrieval and vector search in parallel, then builds a prompt that includes both the SQL result and the relevant document chunks.

## Architecture

```
Question → Router LLM (SQL / RAG / BOTH)
    ↓
SQL path:
  schema = PRAGMA table_info() for all tables
  LLM generates SELECT ...
  execute on SQLite
  format rows as readable text

RAG path:
  embed question → ChromaDB search
  return top-K policy chunks

BOTH:
  run both in parallel
  combine into single prompt → LLM → answer
```

## Database Schema (Demo)

```sql
customers (id, name, email, state, created_at)
products  (id, name, category, price, stock)
orders    (id, customer_id, product_id, quantity, status, created_at)
```

## Stack

| Layer | Tool |
|-------|------|
| Database | SQLite |
| Schema extraction | PRAGMA table_info() |
| Embeddings | Ollama nomic-embed-text |
| Vector DB | ChromaDB |
| Generation | Ollama llama3.2 |

## How to Run

```bash
pip install -r requirements.txt

# Set up demo database + index sample policy docs
python main.py setup

# Ask questions
python main.py ask "how many orders were placed this month?"
python main.py ask "what is our return policy?"
python main.py ask "how many orders did Alice place and what is the return window?"
```

## Interview Insight

> "How does the system know whether to query the database or search documents?"
>
> A routing LLM reads the question and outputs one of three labels: SQL, RAG, or BOTH. The classification prompt tells the LLM: questions about specific counts, totals, or named users → SQL. Questions about policies, procedures, or general information → RAG. The router runs first, then only the needed retrieval path is triggered — no wasted computation.
