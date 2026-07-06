"""
ingest.py — Indexing Pipeline

What this does:
  PDF file → extract text page by page → split into overlapping chunks
  → embed each chunk with Ollama (local, free, unlimited)
  → store vectors + text + metadata in ChromaDB

Run this ONCE per PDF (or when your PDF changes).
The vectorstore is saved to disk so query.py can reuse it without re-embedding.
"""

import os
import fitz  # PyMuPDF
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL     = "nomic-embed-text"     # local embedding model via Ollama
OLLAMA_URL      = "http://localhost:11434"
CHUNK_SIZE      = 500                    # chars per chunk
CHUNK_OVERLAP   = 100                    # overlap between adjacent chunks
VECTORSTORE_DIR = "./vectorstore"        # ChromaDB persists here
COLLECTION_NAME = "pdf_docs"
# ─────────────────────────────────────────────────────────────────────────────


def extract_pages(pdf_path: str) -> list[dict]:
    """
    Extract text from every page of a PDF.
    Returns a list of {text, page_number, source} dicts.

    Why page-by-page?
      So we can attach page number as metadata to every chunk.
      This lets us cite exactly which page an answer came from.
    """
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        text = doc[page_num].get_text()
        if text.strip():  # skip blank pages
            pages.append({
                "text": text,
                "page": page_num + 1,
                "source": os.path.basename(pdf_path),
            })
    doc.close()
    print(f"  Extracted {len(pages)} pages from '{os.path.basename(pdf_path)}'")
    return pages


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Split each page's text into overlapping chunks.

    Why RecursiveCharacterTextSplitter?
      Tries to split on paragraph breaks first, then sentences, then words.
      Preserves natural language boundaries instead of cutting mid-sentence.

    Why overlap?
      Key facts at chunk boundaries stay readable in both adjacent chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []
    for page in pages:
        splits = splitter.split_text(page["text"])
        for i, split in enumerate(splits):
            chunks.append({
                "text": split,
                "page": page["page"],
                "source": page["source"],
                "chunk_id": f"{page['source']}_p{page['page']}_c{i}",
            })

    print(f"  Created {len(chunks)} chunks "
          f"(avg {sum(len(c['text']) for c in chunks)//len(chunks)} chars each)")
    return chunks


def get_collection() -> chromadb.Collection:
    """
    Connect to (or create) a persistent ChromaDB collection.

    OllamaEmbeddingFunction: ChromaDB's built-in Ollama wrapper.
    Calls the local Ollama server to embed text — no API key, no rate limits.
    """
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)

    embedding_fn = OllamaEmbeddingFunction(
        url=OLLAMA_URL,
        model_name=EMBED_MODEL,
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def ingest(pdf_path: str):
    """Full pipeline: PDF → chunks → embeddings → ChromaDB."""
    print(f"\nIngesting: {pdf_path}")

    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages)
    collection = get_collection()

    # Skip chunks already in DB to avoid duplicates
    existing_ids = set(collection.get()["ids"])
    new_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]

    if not new_chunks:
        print("  All chunks already ingested. Nothing to do.")
        return

    print(f"  Embedding {len(new_chunks)} chunks with Ollama (no rate limits)...")

    collection.add(
        ids=[c["chunk_id"] for c in new_chunks],
        documents=[c["text"] for c in new_chunks],
        metadatas=[{"page": c["page"], "source": c["source"]} for c in new_chunks],
    )

    print(f"  Stored {len(new_chunks)} chunks in ChromaDB")
    print(f"  Collection now has {collection.count()} total chunks")
    print(f"  Vectorstore saved to: {VECTORSTORE_DIR}/\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
        print("Example: python ingest.py data/my_document.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]
    if not os.path.exists(pdf_path):
        print(f"Error: File not found — {pdf_path}")
        sys.exit(1)

    ingest(pdf_path)
    print("Done! Now run: python query.py")
