# Project 02 — Website RAG

Index any website and chat with its content.

## What it does

Enter a URL → the crawler scrapes the page and all linked pages → indexes everything → you can ask questions about the site's content.

## Core Concepts

**BFS Crawling** — Breadth-First Search crawls the site level by level. Starts at the root URL, finds all links, visits each one, finds more links. Respects the same domain to avoid crawling the entire internet.

**HTML Cleaning** — raw HTML contains nav bars, footers, scripts. `BeautifulSoup` strips everything except the actual readable content.

**Crawl depth** — how many link-hops away from the root URL to crawl. Depth 1 = root page only. Depth 2 = root + all pages linked from root.

## Architecture

```
URL entered
    ↓
BFS crawler visits page → extracts links → visits those pages
    ↓
BeautifulSoup strips HTML → clean text
    ↓
Chunk → embed → ChromaDB
    ↓
Question → vector search → answer
```

## Stack

| Layer | Tool |
|-------|------|
| Crawling | requests + BeautifulSoup |
| Embeddings | Ollama nomic-embed-text |
| Vector DB | ChromaDB |
| Generation | Ollama llama3.2 |
| UI | Streamlit |

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Paste a URL → set crawl depth → click Index → ask questions.

## CLI

```bash
python main.py index https://example.com --depth 2
python main.py ask "what services does this company offer?"
```
