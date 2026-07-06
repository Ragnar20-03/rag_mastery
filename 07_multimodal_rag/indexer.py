"""
indexer.py — Chunk extracted text and store in ChromaDB.
Same pattern as all previous projects.
"""

import hashlib
import os

import chromadb
import ollama

from processor import process_file

VECTORSTORE_PATH = os.path.join(os.path.dirname(__file__), "vectorstore")
COLLECTION_NAME  = "multimodal"
EMBED_MODEL      = "nomic-embed-text"
CHUNK_SIZE       = 600
CHUNK_OVERLAP    = 120


def get_collection():
    client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _embed(text: str) -> list[float]:
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def _chunk(text: str, source: str, page: int, doc_type: str) -> list[dict]:
    chunks = []
    start  = 0
    idx    = 0
    while start < len(text):
        end        = min(start + CHUNK_SIZE, len(text))
        chunk_text = text[start:end].strip()
        if chunk_text:
            raw_id = f"{source}::page{page}::chunk{idx}"
            chunks.append({
                "id":       hashlib.sha256(raw_id.encode()).hexdigest()[:20],
                "text":     chunk_text,
                "source":   source,
                "page":     page,
                "type":     doc_type,
                "chunk":    idx,
            })
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def index_file(file_path: str):
    """Process one file → chunk → embed → store."""
    print(f"\n{'='*60}")
    print(f"INDEXING: {os.path.basename(file_path)}")
    print(f"{'='*60}")

    pages = process_file(file_path)
    if not pages:
        print("  No content extracted.")
        return

    collection = get_collection()
    total_chunks = 0

    for page in pages:
        chunks = _chunk(page["text"], page["source"], page["page"], page["type"])
        print(f"\n  Page {page['page']} [{page['type']}]: {len(page['text'])} chars → {len(chunks)} chunks")

        for c in chunks:
            preview = c["text"][:60].replace("\n", " ")
            print(f"    Chunk {c['chunk']}: {len(c['text'])} chars | {preview}...")
            print(f"    Embedding ...", end=" ", flush=True)

            vec = _embed(c["text"])
            if not vec:
                print("✗ empty — skipped")
                continue
            print(f"✓ [{len(vec)}-dim]")

            collection.upsert(
                ids=[c["id"]],
                embeddings=[vec],
                documents=[c["text"]],
                metadatas=[{
                    "source": c["source"],
                    "page":   c["page"],
                    "type":   c["type"],
                    "chunk":  c["chunk"],
                }],
            )
            total_chunks += 1

    print(f"\n  ✅ {total_chunks} chunks stored in ChromaDB")
    print(f"{'='*60}\n")


def list_docs() -> list[dict]:
    col = get_collection()
    if col.count() == 0:
        return []
    result = col.get()
    seen   = {}
    for meta in result["metadatas"]:
        s = meta["source"]
        if s not in seen:
            seen[s] = {"source": s, "type": meta["type"], "chunks": 0}
        seen[s]["chunks"] += 1
    return list(seen.values())


def clear_index():
    client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
    client.delete_collection(COLLECTION_NAME)
    print("Index cleared.")
