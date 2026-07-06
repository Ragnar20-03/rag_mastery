"""
indexer.py — Indexes a document into BOTH the graph and ChromaDB.

Two things happen per document:
  1. LLM extracts entities + relationships → stored in NetworkX graph
  2. Text is chunked + embedded → stored in ChromaDB (same as always)
"""

import hashlib
import os
from pathlib import Path

import chromadb
import ollama

from extractor import extract
from graph_store import load_graph, save_graph, add_to_graph

VECTORSTORE_PATH = os.path.join(os.path.dirname(__file__), "vectorstore")
COLLECTION_NAME  = "knowledge_rag"
EMBED_MODEL      = "nomic-embed-text"
CHUNK_SIZE       = 500
CHUNK_OVERLAP    = 100


def get_collection():
    client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _chunk(text: str, source: str) -> list[dict]:
    chunks = []
    start  = 0
    idx    = 0
    while start < len(text):
        end  = min(start + CHUNK_SIZE, len(text))
        body = text[start:end].strip()
        if body:
            raw_id = f"{source}::chunk{idx}"
            chunks.append({
                "id":     hashlib.sha256(raw_id.encode()).hexdigest()[:20],
                "text":   body,
                "source": source,
                "chunk":  idx,
            })
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def index_file(file_path: str):
    name = os.path.basename(file_path)
    text = Path(file_path).read_text(encoding="utf-8", errors="ignore").strip()

    print(f"\n{'='*60}")
    print(f"INDEXING: {name}")
    print(f"{'='*60}")

    # ── Step 1: Extract entities + relationships → graph ─────────────────────
    print(f"\n  STEP 1: Entity Extraction (graph)")
    extracted = extract(text)

    G = load_graph()
    G = add_to_graph(G, extracted["entities"], extracted["relationships"])
    save_graph(G)

    print(f"  Graph now has {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # ── Step 2: Chunk + embed → ChromaDB ─────────────────────────────────────
    print(f"\n  STEP 2: Chunking + Embedding (vector DB)")
    chunks     = _chunk(text, name)
    collection = get_collection()

    print(f"  {len(chunks)} chunks to embed")
    for c in chunks:
        preview = c["text"][:60].replace("\n", " ")
        print(f"    Chunk {c['chunk']}: {preview}...")
        print(f"    Embedding ...", end=" ", flush=True)

        vec = ollama.embeddings(model=EMBED_MODEL, prompt=c["text"])["embedding"]
        if not vec:
            print("✗ empty — skipped")
            continue
        print(f"✓ [{len(vec)}-dim]")

        collection.upsert(
            ids=[c["id"]],
            embeddings=[vec],
            documents=[c["text"]],
            metadatas=[{"source": c["source"], "chunk": c["chunk"]}],
        )

    print(f"\n  ✅ Done — {len(chunks)} chunks in ChromaDB, graph saved")
    print(f"{'='*60}\n")


def list_docs() -> list[str]:
    col = get_collection()
    if col.count() == 0:
        return []
    result = col.get()
    return list({m["source"] for m in result["metadatas"]})


def clear_all():
    import chromadb as _c
    _c.PersistentClient(path=VECTORSTORE_PATH).delete_collection(COLLECTION_NAME)
    from graph_store import clear_graph
    clear_graph()
    print("Index and graph cleared.")
