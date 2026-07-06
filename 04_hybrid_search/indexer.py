"""
indexer.py — Dual Indexing: ChromaDB (vectors) + BM25 (keywords)

What's new vs Project 3:
  Every chunk gets stored in TWO places:
  1. ChromaDB → for semantic/vector search
  2. BM25 corpus (pickle file) → for keyword search

  Why two indexes?
    ChromaDB stores 768-dim vectors — great for meaning-based search.
    BM25 stores word frequencies — great for exact keyword matching.
    At query time, both are searched in parallel and results are merged.

  Why pickle for BM25?
    BM25 is not a database — it's an in-memory algorithm.
    We save the raw text corpus to disk as a pickle file.
    At query time we load the corpus and rebuild the BM25 index (fast, <1s).
"""

import os
import pickle
import uuid
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


# ── Config ────────────────────────────────────────────────────────────────────

EMBED_MODEL     = "nomic-embed-text"
OLLAMA_URL      = "http://localhost:11434"
CHUNK_SIZE      = 600
CHUNK_OVERLAP   = 120
VECTORSTORE_DIR = "./vectorstore"
BM25_DIR        = "./bm25_index"
COLLECTION_NAME = "hybrid_docs"

os.makedirs(BM25_DIR, exist_ok=True)
BM25_CORPUS_PATH = os.path.join(BM25_DIR, "corpus.pkl")

# ─────────────────────────────────────────────────────────────────────────────


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    embedding_fn = OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def tokenize(text: str) -> list[str]:
    """
    Convert text to a list of lowercase words.

    BM25 works on tokens (words), not embeddings.
    Simple whitespace split + lowercase is enough for most use cases.
    In production you'd also remove stopwords, apply stemming, etc.

    Example:
      "The Vacation Policy" → ["the", "vacation", "policy"]
    """
    return text.lower().split()


def load_corpus() -> list[dict]:
    """Load the saved BM25 corpus from disk. Returns empty list if none exists."""
    if os.path.exists(BM25_CORPUS_PATH):
        with open(BM25_CORPUS_PATH, "rb") as f:
            return pickle.load(f)
    return []


def save_corpus(corpus: list[dict]):
    """Persist the BM25 corpus to disk as a pickle file."""
    with open(BM25_CORPUS_PATH, "wb") as f:
        pickle.dump(corpus, f)


def build_bm25_index(corpus: list[dict]) -> BM25Okapi:
    """
    Build BM25 index from the full corpus.

    BM25 does NOT support incremental updates.
    Every time a new document is added, we must rebuild the full index.
    This is fast for small-medium corpora (<100k chunks).
    For very large corpora, use Elasticsearch which supports incremental BM25.
    """
    tokenized_corpus = [tokenize(doc["text"]) for doc in corpus]
    return BM25Okapi(tokenized_corpus)


def chunk_document(doc: dict) -> tuple[str, list[dict]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    doc_id = str(uuid.uuid4())
    splits = splitter.split_text(doc["text"])

    print(f"\n{'='*60}")
    print(f"[Chunking] {doc['filename']}")
    print(f"  Total text : {len(doc['text']):,} chars")
    print(f"  chunk_size : {CHUNK_SIZE} | overlap: {CHUNK_OVERLAP}")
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
    Index one document into BOTH ChromaDB and BM25.

    Step 1: Chunk the document
    Step 2: Add new chunks to ChromaDB (with embeddings)
    Step 3: Add new chunks to BM25 corpus and save to disk
    """
    doc_id, chunks = chunk_document(doc)
    collection = get_collection()

    # ── Step 2: ChromaDB (vector search) ─────────────────────────────────────
    existing_ids = set(collection.get()["ids"])
    new_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if new_chunks:
        print(f"\n[Vector Index] Embedding {len(new_chunks)} chunks → ChromaDB")
        print(f"  nomic-embed-text converts each chunk to a 768-dim vector")
        print(f"  These vectors enable semantic/meaning-based search")
        collection.add(
            ids       = [c["id"]   for c in new_chunks],
            documents = [c["text"] for c in new_chunks],
            metadatas = [{
                "doc_id":      c["doc_id"],
                "filename":    c["filename"],
                "file_type":   c["file_type"],
                "chunk_index": c["chunk_index"],
            } for c in new_chunks],
        )
        print(f"  ChromaDB total: {collection.count()} chunks")

    # ── Step 3: BM25 corpus (keyword search) ─────────────────────────────────
    corpus = load_corpus()
    existing_corpus_ids = {d["id"] for d in corpus}
    new_bm25 = [c for c in new_chunks if c["id"] not in existing_corpus_ids]

    if new_bm25:
        print(f"\n[BM25 Index] Adding {len(new_bm25)} chunks to keyword index")
        print(f"  BM25 tokenizes text into words and scores by term frequency + rarity")
        print(f"  Great for exact keyword matches: names, codes, section numbers")
        for c in new_bm25:
            corpus.append({
                "id":        c["id"],
                "text":      c["text"],
                "filename":  c["filename"],
                "file_type": c["file_type"],
                "doc_id":    c["doc_id"],
            })
        save_corpus(corpus)
        print(f"  BM25 corpus total: {len(corpus)} chunks  →  saved to {BM25_CORPUS_PATH}")

    return doc_id


def list_documents() -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.get(include=["metadatas"])
    seen: dict[str, dict] = {}
    for meta in result["metadatas"]:
        if meta["doc_id"] not in seen:
            seen[meta["doc_id"]] = {
                "doc_id":      meta["doc_id"],
                "filename":    meta["filename"],
                "file_type":   meta["file_type"],
                "chunk_count": 0,
            }
        seen[meta["doc_id"]]["chunk_count"] += 1
    return list(seen.values())


def clear_index():
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
        print("[Clear] ChromaDB collection deleted.")
    except Exception:
        pass
    if os.path.exists(BM25_CORPUS_PATH):
        os.remove(BM25_CORPUS_PATH)
        print("[Clear] BM25 corpus deleted.")
    print("[Clear] Index wiped.")
