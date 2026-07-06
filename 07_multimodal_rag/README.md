# Project 07 — Multimodal RAG

Index images alongside PDFs and text. Ask questions that require understanding both visual content and documents together.

## What it does

Upload a mix of images (PNG, JPG) and PDFs. The system converts images to text descriptions using a vision model, then indexes everything into the same vector store. Ask any question — it retrieves the most relevant content whether it lives in a PDF page or an image.

## The Core Problem This Solves

Standard RAG is text-only. But real information often lives in images: charts, diagrams, photos, screenshots, scanned documents. Multimodal RAG converts visual content to searchable text so it can be retrieved alongside regular documents.

## Core Concepts

**Vision model (moondream)** — a small vision-language model that takes an image as input and outputs a text description. The image is encoded as base64 and sent to `ollama.chat()` with a prompt like "Describe this image in detail." The text description is what gets chunked and indexed — not the image itself.

**Why not OCR?** — OCR (Optical Character Recognition) only extracts text printed in the image. It fails on charts, diagrams, photographs, or anything that isn't typed text. A vision model understands the visual content and describes it, including what a graph shows or what a diagram represents.

**Unified index** — image descriptions and PDF text go into the same ChromaDB collection. Metadata marks the `type` field as `"image_description"` or `"pdf_page"` so you can trace back what source answered the question.

**Per-page PDF extraction** — pdfplumber extracts text one page at a time. Each page becomes its own set of chunks with page number stored in metadata.

## Architecture

```
Input files
    ↓
.jpg/.png → base64 encode → moondream vision model → text description
.pdf      → pdfplumber → extract text per page

    ↓
Chunk text (whether from image or PDF)
Add metadata: {source: filename, type: "image_description" | "pdf_page", page: N}

    ↓
Embed → ChromaDB

    ↓
Question → vector search → retrieve chunks (from any source type)
         → LLM → answer citing source file + type
```

## Stack

| Layer | Tool |
|-------|------|
| Vision model | Ollama moondream |
| PDF extraction | pdfplumber |
| Embeddings | Ollama nomic-embed-text |
| Vector DB | ChromaDB |
| Generation | Ollama llama3.2 |

## How to Run

```bash
# Pull moondream first (~1.7GB, one-time download)
ollama pull moondream

pip install -r requirements.txt

# Index a folder of mixed files
python main.py index ./documents/

# Ask questions
python main.py ask "what does the architecture diagram show?"
python main.py ask "what are the revenue figures from Q3?"
```

## Interview Insight

> "How do you make images searchable in a RAG system?"
>
> We use a vision model (moondream) to convert each image into a text description. That description is then chunked and embedded exactly like any other text. The key insight is that we never store the raw image in the vector database — we store its meaning as text, which makes it directly comparable to text from PDFs and documents using the same embedding space.
