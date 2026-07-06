# RAG Mastery — 9 Projects from Scratch

A progressive series of 9 Retrieval-Augmented Generation (RAG) projects built from the ground up to master every core concept in modern AI retrieval systems.

**Stack:** Python · Ollama (local LLMs) · ChromaDB · SQLite · NetworkX · LangChain

**Models:** `llama3.2` (generation) · `nomic-embed-text` (embeddings) · `moondream` (vision)

---

## Projects

| # | Project | Key Concepts | Difficulty |
|---|---------|-------------|------------|
| [01](./01_pdf_chat/) | PDF Chat Assistant | PDF loading, chunking, vector search, citations | ⭐⭐ |
| [02](./02_website_rag/) | Website RAG | Web scraping, BFS crawling, HTML cleaning | ⭐⭐⭐ |
| [03](./03_multi_doc_kb/) | Multi-Document Knowledge Base | Multiple file types, metadata filtering, document management | ⭐⭐⭐ |
| [04](./04_hybrid_search/) | Hybrid Search | BM25 + vector search, RRF merging, cross-encoder reranking | ⭐⭐⭐⭐ |
| [05](./05_github_rag/) | GitHub Codebase RAG | AST parsing, code chunking, GitHub URL cloning | ⭐⭐⭐⭐ |
| [06](./06_sql_rag/) | SQL + RAG | Text-to-SQL, structured + unstructured hybrid retrieval | ⭐⭐⭐⭐ |
| [07](./07_multimodal_rag/) | Multimodal RAG | Vision models, image understanding, PDF extraction | ⭐⭐⭐⭐ |
| [08](./08_knowledge_graph_rag/) | Knowledge Graph RAG | Entity extraction, graph traversal, hybrid graph + vector | ⭐⭐⭐⭐⭐ |
| [09](./09_agentic_rag/) | Agentic RAG | ReAct pattern, tool calling, dynamic multi-step reasoning | ⭐⭐⭐⭐⭐ |

---

## Architecture Progression

```
Project 01-03:  Document → Chunk → Embed → Store → Retrieve → Answer
                (basic RAG pipeline)

Project 04:     Document → Chunk → [Vector Search + BM25] → RRF → Rerank → Answer
                (hybrid retrieval)

Project 05:     Code → AST Parse → Embed → Store → Retrieve → Answer
                (code-aware chunking)

Project 06:     Question → Router → [SQL Database | Policy Docs] → Answer
                (structured + unstructured)

Project 07:     Image/PDF → [OCR | Vision Model] → Text → Embed → Retrieve → Answer
                (multimodal input)

Project 08:     Text → [Entity Extraction → Graph] + [Chunk → Vector DB] → Hybrid Answer
                (knowledge graph + vector)

Project 09:     Question → Agent → [Think → Pick Tool → Observe → Repeat] → Answer
                (dynamic reasoning)
```

---

## Quick Start

Each project is self-contained. Pick any one:

```bash
cd 01_pdf_chat
pip install -r requirements.txt
streamlit run app.py
```

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.ai) installed and running locally
- Pull required models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
ollama pull moondream        # only for project 07
```
