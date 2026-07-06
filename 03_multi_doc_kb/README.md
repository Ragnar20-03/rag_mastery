# Project 03 — Multi-Document Knowledge Base

A knowledge base that indexes multiple file types and lets you filter by document type when searching.

## What it does

Upload PDFs, Word docs, PowerPoints, Markdown files, HTML, or plain text. Ask questions across all documents or filter to search only specific file types.

## Core Concepts

**Multi-format loading** — auto-detects file type from extension and dispatches to the right loader. No manual format selection needed.

**Metadata filtering** — every chunk stores its source file type as metadata. Search can be filtered: "search only in PDFs" or "search only in Markdown files."

**Document management** — index, list, and delete individual documents without wiping the entire database.

## Supported Formats

| Format | Loader |
|--------|--------|
| PDF | pdfplumber |
| DOCX | python-docx |
| PPTX | python-pptx |
| Markdown | direct read |
| TXT | direct read |
| HTML | BeautifulSoup |

## Architecture

```
File upload → detect extension → appropriate loader → clean text
    ↓
Chunk with metadata (filename, file_type, chunk_index)
    ↓
Embed → ChromaDB with metadata
    ↓
Query with optional metadata filter → vector search → answer
```

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload any supported file → filter by type → ask questions.

## CLI

```bash
python main.py index report.pdf
python main.py index notes.md
python main.py ask "what are the key findings?" --type pdf
python main.py list
python main.py delete report.pdf
```
