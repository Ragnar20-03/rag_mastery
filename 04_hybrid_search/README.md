# Project 04 — Hybrid Search

Combines keyword search (BM25) and semantic search (vector) for far better retrieval than either alone.

## What it does

Index documents then search them using both BM25 and vector similarity simultaneously. A fusion algorithm merges both ranked lists. An optional cross-encoder reranker then re-scores the top results to pick the single best answer.

## The Problem with Pure Vector Search

Vector search finds semantically similar content — "car" matches "automobile." But it misses exact keyword matches. If you search for a rare product code `SKU-X7742`, vector search may return completely unrelated products that happen to be semantically close. BM25 would find it instantly.

The reverse is also true — BM25 fails on paraphrasing. Hybrid search gets the best of both.

## Core Concepts

**BM25** — keyword-based scoring. Rare words score higher (IDF). Scores how often your query terms appear in each document chunk. No embeddings involved — pure text matching.

**Vector Search** — semantic matching using embeddings. Finds meaning, not just exact words.

**Reciprocal Rank Fusion (RRF)** — merges two ranked lists without needing raw scores (which use different scales). Formula:
```
rrf_score = 1/(60 + rank_in_vector_list) + 1/(60 + rank_in_bm25_list)
```
Higher combined score = chunk appears high in both lists.

**Cross-Encoder Reranker** — takes the top-K RRF results and re-scores each by reading the (query + chunk) pair together. Much more accurate than embedding similarity alone. Uses `cross-encoder/ms-marco-MiniLM-L-6-v2`.

## Architecture

```
Document → Chunk → embed → ChromaDB
                 → BM25 index (saved as corpus.pkl)

Query → Vector Search (top 20) + BM25 Search (top 20)
      → RRF Fusion → top 10
      → Cross-Encoder Rerank → top 3
      → LLM → Answer
```

## Stack

| Layer | Tool |
|-------|------|
| Keyword search | rank_bm25 |
| Embeddings | Ollama nomic-embed-text |
| Vector DB | ChromaDB |
| Reranker | sentence-transformers (cross-encoder) |
| Generation | Ollama llama3.2 |

## How to Run

```bash
pip install -r requirements.txt
python main.py index documents/
python main.py ask "your question here"
```

## Interview Insight

> "Why not just use vector search?"
>
> Vector search misses rare keywords and exact IDs. BM25 misses paraphrasing. Hybrid covers both gaps. Cross-encoder reranking then sorts the merged results much more accurately than either retriever alone because it reads the query and passage together, not independently.
