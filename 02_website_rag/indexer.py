"""
indexer.py — Chunking + Embedding + ChromaDB Storage

Takes scraped page dicts {url, title, text} and stores them as
searchable vector embeddings in ChromaDB.

Conceptually identical to ingest.py in Project 1.
The only difference: metadata tracks URLs/titles, not page numbers.
"""

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ── Config ────────────────────────────────────────────────────────────────────

EMBED_MODEL     = "nomic-embed-text"       # local embedding model via Ollama
OLLAMA_URL      = "http://localhost:11434"
CHUNK_SIZE      = 600                      # slightly larger than Project 1 (web pages are denser)
CHUNK_OVERLAP   = 120                      # 20% overlap — enough to preserve cross-boundary context
VECTORSTORE_DIR = "./vectorstore"
COLLECTION_NAME = "website_docs"

# ─────────────────────────────────────────────────────────────────────────────


def get_collection() -> chromadb.Collection:
    """
    Connect to (or create) the persistent ChromaDB collection.

    PersistentClient: saves the vector index to disk at VECTORSTORE_DIR.
    This means you don't re-embed everything every time you restart —
    the vectors survive between sessions.

    OllamaEmbeddingFunction: ChromaDB's built-in Ollama adapter.
    When you call collection.add(documents=[...]), ChromaDB automatically
    calls Ollama to embed them. You never call the embedding model directly.
    """
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)

    embedding_fn = OllamaEmbeddingFunction(
        url=OLLAMA_URL,
        model_name=EMBED_MODEL,
    )

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for semantic search
    )


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Split each page's text into overlapping chunks.

    Why chunk at all?
      Embedding models have a token limit (~512 tokens for nomic-embed-text).
      More importantly: embedding a full page loses precision.
      A 3000-word page embedded as one vector averages across all topics on the page.
      A 600-char chunk embedded as one vector is tightly focused on one idea.
      Tighter focus → better retrieval accuracy.

    Why overlap?
      A sentence that spans the boundary between chunk N and chunk N+1 appears
      fully in both. Without overlap, you'd get half-sentences at boundaries
      that make no sense in isolation.

    Chunk ID design:
      We need a stable, unique ID per chunk so we can deduplicate on re-runs.
      Format: "{url}__chunk_{index}" — deterministic, human-readable, unique.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],  # try paragraph → line → word → char
    )

    chunks = []
    for page in pages:
        splits = splitter.split_text(page["text"])
        for i, split in enumerate(splits):
            chunks.append({
                "id":          f"{page['url']}__chunk_{i}",
                "text":        split,
                "url":         page["url"],
                "title":       page["title"],
                "chunk_index": i,
            })

    return chunks


def index_pages(pages: list[dict]):
    """
    Full pipeline: scraped pages → chunks → embeddings → ChromaDB.

    Deduplication:
      We fetch all existing IDs from the collection before adding.
      If a chunk ID already exists, we skip it.
      This makes re-runs safe — you can point at the same URL twice without
      ending up with duplicate chunks distorting retrieval scores.
    """
    if not pages:
        print("No pages to index.")
        return

    print(f"\nIndexing {len(pages)} page(s)...")

    chunks = chunk_pages(pages)
    total_chars = sum(len(c["text"]) for c in chunks)
    avg_chars = total_chars // len(chunks) if chunks else 0
    print(f"  Created {len(chunks)} chunks (avg {avg_chars} chars each)")

    collection = get_collection()

    # Deduplication: skip chunks we've already embedded and stored
    existing_ids = set(collection.get()["ids"])
    new_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if not new_chunks:
        print("  All chunks already indexed. Nothing to do.")
        return

    print(f"  Embedding {len(new_chunks)} new chunk(s) with Ollama...")
    print("  (This calls the local nomic-embed-text model — no API key needed)")

    # collection.add() does three things at once:
    # 1. Embeds each document by calling the OllamaEmbeddingFunction
    # 2. Stores the embedding vectors in the HNSW index (for fast similarity search)
    # 3. Stores the original text + metadata for retrieval
    collection.add(
        ids       = [c["id"]    for c in new_chunks],
        documents = [c["text"]  for c in new_chunks],
        metadatas = [{
            "url":         c["url"],
            "title":       c["title"],
            "chunk_index": c["chunk_index"],
        } for c in new_chunks],
    )

    print(f"  Stored {len(new_chunks)} chunk(s)")
    print(f"  Collection total: {collection.count()} chunks")
    print(f"  Vectorstore saved to: {VECTORSTORE_DIR}/")


def clear_index():
    """
    Delete the entire collection and start fresh.

    Useful when you want to re-index a site from scratch
    (e.g., after the site content changed significantly).
    """
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Cleared collection '{COLLECTION_NAME}'.")
    except Exception:
        print("No existing index to clear.")
