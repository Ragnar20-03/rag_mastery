# Project 01 — PDF Chat Assistant

Chat with any PDF document. Ask questions, get answers with exact page citations.

## What it does

Upload a PDF → ask questions in plain English → get answers citing the exact page the information came from.

## Core Concepts

**Chunking** — splits the PDF into overlapping 600-character pieces so no context is lost at boundaries.

**Embeddings** — each chunk is converted into a 768-dimensional vector using `nomic-embed-text`. Similar meaning = similar vector = close in vector space.

**Vector Search** — your question is embedded into the same space. ChromaDB finds the chunks whose vectors are closest to the question vector.

**RAG Pipeline:**
```
PDF → extract text → split into chunks → embed each chunk → store in ChromaDB
Question → embed → find top-K similar chunks → send to LLM with chunks as context → answer
```

## Stack

| Layer | Tool |
|-------|------|
| PDF extraction | pdfplumber |
| Embeddings | Ollama nomic-embed-text |
| Vector DB | ChromaDB |
| Generation | Ollama llama3.2 |
| UI | Streamlit |

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a PDF → ask questions in the chat.

## CLI

```bash
python main.py index document.pdf
python main.py ask "what is the main argument?"
```
