"""
indexer.py — Chunking + Embedding + ChromaDB storage

Takes a loaded document dict {filename, file_type, text}
and stores it as searchable vectors with rich metadata.

New in Project 3:
  - doc_id per document (for deletion without clearing everything)
  - file_type stored in metadata (enables metadata filtering in retrieval)
  - Detailed chunk logs so you can see exactly what's being stored
"""

import uuid
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ── Config ────────────────────────────────────────────────────────────────────

EMBED_MODEL     = "nomic-embed-text"
OLLAMA_URL      = "http://localhost:11434"
CHUNK_SIZE      = 600    # characters per chunk
CHUNK_OVERLAP   = 120    # overlap between adjacent chunks (20% of chunk_size)
VECTORSTORE_DIR = "./vectorstore"
COLLECTION_NAME = "multi_docs"

# ─────────────────────────────────────────────────────────────────────────────


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    embedding_fn = OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def chunk_document(doc: dict) -> tuple[str, list[dict]]:
    """
    Split document text into overlapping chunks.

    Why RecursiveCharacterTextSplitter?
      It tries to split on natural boundaries in order:
        1. Double newline (paragraph boundary) — best split
        2. Single newline (line boundary)
        3. Space (word boundary)
        4. Character (last resort)
      This means chunks almost never cut in the middle of a word or sentence.

    Returns:
      (doc_id, list of chunk dicts)

    doc_id: a UUID generated fresh for each document.
      All chunks from the same document share this doc_id.
      This lets us delete an entire document by deleting all chunks with that doc_id.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    doc_id = str(uuid.uuid4())
    splits = splitter.split_text(doc["text"])

    print(f"\n{'='*60}")
    print(f"[Chunking] {doc['filename']}")
    print(f"  Total text : {len(doc['text']):,} characters")
    print(f"  chunk_size : {CHUNK_SIZE} chars")
    print(f"  overlap    : {CHUNK_OVERLAP} chars  (means last {CHUNK_OVERLAP} chars of chunk N")
    print(f"               are repeated at the start of chunk N+1)")
    print(f"  Result     : {len(splits)} chunks")
    print(f"{'='*60}")

    chunks = []
    for i, text in enumerate(splits):
        preview = text[:70].replace("\n", " ")
        print(f"  chunk {i+1:>3}/{len(splits)} | {len(text):>4} chars | \"{preview}...\"")

        chunks.append({
            "id":          f"{doc_id}__chunk_{i}",
            "text":        text,
            "doc_id":      doc_id,
            "filename":    doc["filename"],
            "file_type":   doc["file_type"],
            "chunk_index": i,
        })

    return doc_id, chunks


def index_document(doc: dict) -> str:
    """
    Full pipeline: doc dict → chunks → embeddings → ChromaDB.
    Returns the doc_id so callers can track or delete this document later.
    """
    doc_id, chunks = chunk_document(doc)
    collection = get_collection()

    existing_ids = set(collection.get()["ids"])
    new_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if not new_chunks:
        print(f"\n[Embedding] All chunks already in index — skipping.")
        return doc_id

    print(f"\n[Embedding] {len(new_chunks)} chunks → Ollama ({EMBED_MODEL})")
    print(f"  Each chunk becomes a 768-dimensional vector.")
    print(f"  Similar meaning = similar vector = close in 768D space.")
    print(f"  Sending to Ollama... (this may take a moment)")

    collection.add(
        ids       = [c["id"]    for c in new_chunks],
        documents = [c["text"]  for c in new_chunks],
        metadatas = [{
            "doc_id":      c["doc_id"],
            "filename":    c["filename"],
            "file_type":   c["file_type"],
            "chunk_index": c["chunk_index"],
        } for c in new_chunks],
    )

    print(f"\n[Stored] {len(new_chunks)} chunks from '{doc['filename']}'")
    print(f"  doc_id          : {doc_id}")
    print(f"  file_type       : {doc['file_type']}")
    print(f"  Collection total: {collection.count()} chunks")
    print(f"  Vectorstore     : {VECTORSTORE_DIR}/")

    return doc_id


def list_documents() -> list[dict]:
    """
    Return one entry per unique document in the index.
    We scan all chunk metadata and deduplicate by doc_id.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    result = collection.get(include=["metadatas"])
    seen: dict[str, dict] = {}
    for meta in result["metadatas"]:
        if meta["doc_id"] not in seen:
            seen[meta["doc_id"]] = {
                "doc_id":    meta["doc_id"],
                "filename":  meta["filename"],
                "file_type": meta["file_type"],
            }

    # Count chunks per document
    for meta in result["metadatas"]:
        seen[meta["doc_id"]].setdefault("chunk_count", 0)
        seen[meta["doc_id"]]["chunk_count"] += 1

    return list(seen.values())


def delete_document(doc_id: str):
    """
    Delete all chunks belonging to one document.

    ChromaDB's where= filter lets us delete by metadata value.
    We never have to clear the whole index — surgical deletion.
    """
    collection = get_collection()
    collection.delete(where={"doc_id": doc_id})
    print(f"\n[Delete] Removed all chunks for doc_id={doc_id[:8]}...")


def clear_index():
    """Wipe everything and start fresh."""
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
        print("[Clear] Index wiped.")
    except Exception:
        print("[Clear] Nothing to clear.")
