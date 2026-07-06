# Project 05 — GitHub Codebase RAG

Ask questions about any codebase. Give it a GitHub URL or a local folder — it parses, indexes, and answers.

## What it does

Point it at a GitHub repo → it clones the repo, parses every file, chunks code intelligently (functions and classes as units, not arbitrary 600-char splits), embeds, stores, and lets you ask natural language questions like "what does the auth middleware do?" or "how is the database connection pooled?"

## The Key Difference from Other Projects

Normal RAG splits text at character boundaries. That's fine for prose. But splitting a Python function in the middle of its body destroys meaning. This project uses **AST parsing** — it understands the structure of the code.

## Core Concepts

**AST Parsing (Python files)** — Python's built-in `ast` module parses source code into a tree of nodes. We extract:
- Top-level functions (`def`)
- Classes (`class`) and all their methods

Each function/class/method becomes one chunk. It can never be split at an arbitrary boundary.

**Line-based fallback (other languages)** — For JS, Java, Go, etc., we use a sliding window over lines rather than characters. Less precise than AST but better than char-based splitting.

**Metadata per chunk** — every chunk stores:
```python
{
  "file_path": "src/auth/middleware.py",
  "chunk_type": "function",   # or "class", "method"
  "chunk_name": "verify_token",
  "start_line": 42,
  "end_line": 67,
  "language": "python"
}
```

**GitHub cloning** — `gitpython` clones the repo to a temp folder, indexing runs, temp folder is deleted. URL validation rejects `/tree/main/subfolder` URLs (must be the root repo URL).

## Architecture

```
GitHub URL → git clone to temp folder
    ↓
Walk directory (skip node_modules, .git, __pycache__, venv)
    ↓
.py files → ast.iter_child_nodes() → function/class chunks
other files → sliding line window → line chunks
    ↓
Embed each chunk → ChromaDB with metadata
    ↓
Question → optional filter (language, chunk_type)
         → vector search → top-K chunks
         → LLM prompt with file path + line numbers
         → Answer with citations
```

## Stack

| Layer | Tool |
|-------|------|
| Code parsing | Python `ast` module |
| Repo cloning | gitpython |
| Embeddings | Ollama nomic-embed-text |
| Vector DB | ChromaDB |
| Generation | Ollama llama3.2 |

## How to Run

```bash
pip install -r requirements.txt

# Index a GitHub repo
python main.py index https://github.com/username/reponame

# Index a local folder
python main.py index ./my_project

# Ask questions
python main.py ask "how does authentication work?"
python main.py ask "what does the Parser class do?"

# Filter by language or chunk type
python main.py ask "show me all database functions" --language python --type function
```

## Important: GitHub URLs

Use the **root** repo URL, not a subfolder URL:
```
✅  https://github.com/username/repo
❌  https://github.com/username/repo/tree/main/src
```

## Interview Insight

> "How do you chunk code differently from regular text?"
>
> For Python we use AST — the `ast` module gives us every function and class as a node with exact start/end lines. We extract each as its own chunk so a function is never split mid-body. For other languages we fall back to a sliding line window. The key improvement over character-based chunking is that semantic units (functions, classes) stay intact, so retrieval finds the complete implementation not a fragment.
