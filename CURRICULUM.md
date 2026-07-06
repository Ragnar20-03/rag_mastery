# RAG Mastery Curriculum

Goal: Build 11 progressively harder RAG projects. Master every concept. Be interview-ready.

## Stack (used across all projects)

| Layer | Tool | Detail |
|-------|------|--------|
| Embeddings | Ollama | `nomic-embed-text` (local, free, unlimited) |
| Generation | Ollama | `llama3.2` (local LLM) |
| Vector DB | ChromaDB | Persistent local storage |
| Text Splitting | LangChain | `RecursiveCharacterTextSplitter` |

---

## Projects

### ✅ 01 — PDF Chat Assistant (`01_pdf_chat/`)
**Goal:** Chat with a single PDF.

Key concepts: PDF loading, chunking, embeddings, vector DB, similarity search, prompt template, basic retrieval.

---

### ✅ 02 — Website RAG (`02_website_rag/`)
**Goal:** Ask questions about any website.

Key concepts: Web scraping, HTML parsing, BFS crawling, boilerplate removal, metadata, multiple URLs.

---

### 🔜 03 — Multi-Document Knowledge Base (`03_multi_doc_kb/`)
**Goal:** Support PDF, DOCX, Markdown, TXT, HTML, PPTX in one system.

Key concepts: Multiple loaders, metadata filtering, collections, upload API, document management.

---

### 04 — Hybrid Search (`04_hybrid_search/`)
**Goal:** Combine vector search + keyword search for better retrieval.

Key concepts: BM25, hybrid retrieval, cross encoder, reranker, Reciprocal Rank Fusion.

---

### 05 — GitHub Codebase RAG (`05_github_rag/`) ⭐⭐⭐⭐⭐
**Goal:** Upload a repo, ask about code, generate architecture diagrams.

Key concepts: Tree-sitter, AST, code chunking, repository indexing, dependency graph.

---

### 06 — API Documentation RAG (`06_api_docs_rag/`)
**Goal:** Upload API docs, ask questions, generate code examples.

Key concepts: Versioning, API references, structured documentation, code generation.

---

### 07 — SQL + RAG (`07_sql_rag/`)
**Goal:** Answer questions that need both SQL data and document retrieval.

Key concepts: SQL agent, text-to-SQL, hybrid retrieval (structured + unstructured).

---

### 08 — Multi-modal RAG (`08_multimodal_rag/`)
**Goal:** Handle PDFs with images, invoices, charts, tables.

Key concepts: OCR, vision models, image embeddings, table extraction.

---

### 09 — Knowledge Graph RAG (`09_knowledge_graph_rag/`) ⭐⭐⭐⭐⭐⭐
**Goal:** Build a graph of entities and relationships, query by traversal.

Key concepts: Neo4j, Cypher, entity extraction, graph traversal, hybrid graph + vector retrieval.

---

### 10 — Agentic RAG (`10_agentic_rag/`)
**Goal:** An agent that decides which retrieval strategy to use per question.

Key concepts: LangGraph, planning, tool selection, iterative retrieval.

---

### 11 — Enterprise AI Assistant (`11_enterprise_assistant/`) ⭐⭐⭐⭐⭐⭐⭐
**Goal:** Everything combined — multi-source, auth, memory, deployment, evaluation.

Key concepts: Multi-source retrieval, authentication, memory, deployment, RAG evaluation.

---

## Notes System

Each project has a dedicated notes file with deep concept explanations + interview Q&As.

```
notes/
└── 04_hybrid_search/
    └── notes.md   ✅
```

Remaining project notes will be added as we build each one.

---

## Interview Prep Notes

Every project covers:
- Why this retrieval approach over alternatives
- Chunking strategy and trade-offs
- Embedding model choice and alternatives
- When this architecture breaks and how to fix it
