"""
rag.py — Vector search over policy documents.

Same pattern as all previous projects:
  index_docs()  — chunk + embed docs into ChromaDB
  search_docs() — embed question → find similar chunks
"""

import os
from pathlib import Path

import chromadb
import ollama

VECTORSTORE_PATH = os.path.join(os.path.dirname(__file__), "vectorstore")
COLLECTION_NAME  = "policy_docs"
EMBED_MODEL      = "nomic-embed-text"
CHUNK_SIZE       = 500
CHUNK_OVERLAP    = 100
DOCS_DIR         = os.path.join(os.path.dirname(__file__), "docs")


def get_collection():
    client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _embed(text: str) -> list[float]:
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def _chunk_text(text: str, filename: str) -> list[dict]:
    """Split text into overlapping chunks."""
    chunks = []
    start  = 0
    idx    = 0
    while start < len(text):
        end  = min(start + CHUNK_SIZE, len(text))
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                "id":       f"{filename}__{idx}",
                "text":     chunk_text,
                "filename": filename,
                "chunk":    idx,
            })
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def index_docs():
    """Read all .txt files in docs/, chunk, embed, store in ChromaDB."""
    collection = get_collection()

    print(f"\n{'='*60}")
    print(f"INDEXING POLICY DOCS")
    print(f"{'='*60}")

    for filepath in sorted(Path(DOCS_DIR).glob("*.txt")):
        text   = filepath.read_text(encoding="utf-8")
        chunks = _chunk_text(text, filepath.name)

        print(f"\n  File: {filepath.name}  ({len(text)} chars → {len(chunks)} chunks)")

        ids, embeddings, documents, metadatas = [], [], [], []
        for c in chunks:
            print(f"    Chunk {c['chunk']}: {len(c['text'])} chars | embedding ...", end=" ", flush=True)
            vec = _embed(c["text"])
            print(f"✓")
            ids.append(c["id"])
            embeddings.append(vec)
            documents.append(c["text"])
            metadatas.append({"filename": c["filename"], "chunk": c["chunk"]})

        collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    total = collection.count()
    print(f"\n  Total chunks in ChromaDB: {total}")
    print(f"{'='*60}\n")


def search_docs(question: str, top_k: int = 3) -> list[dict]:
    """Embed question → find top_k most similar doc chunks."""
    collection = get_collection()

    print(f"\n{'='*60}")
    print(f"RAG SEARCH")
    print(f"  Question : {question}")
    print(f"  Embedding question ...", end=" ", flush=True)

    vec    = _embed(question)
    print(f"✓")

    result = collection.query(
        query_embeddings=[vec],
        n_results=min(top_k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    print(f"\n  ── Retrieved chunks ──────────────────────────────────")
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        score = round(1 - dist, 4)
        print(f"  score={score}  {meta['filename']}  chunk {meta['chunk']}")
        print(f"    {doc[:100]}...")
        chunks.append({"text": doc, "score": score, "filename": meta["filename"]})

    print(f"{'='*60}")
    return chunks


def is_indexed() -> bool:
    try:
        return get_collection().count() > 0
    except Exception:
        return False
