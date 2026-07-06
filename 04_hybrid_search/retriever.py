"""
retriever.py — 3-Stage Hybrid Retrieval Pipeline

Stage 1a — Vector Search (ChromaDB)
  Embed the query → find chunks with similar meaning
  Good for: conceptual questions, paraphrases, synonyms

Stage 1b — BM25 Keyword Search
  Tokenize the query → find chunks with matching words
  Good for: exact names, codes, section numbers, IDs

Stage 2 — Reciprocal Rank Fusion (RRF)
  Merge the two ranked lists into one using rank positions
  Formula: RRF_score = 1/(60+rank_vector) + 1/(60+rank_bm25)

Stage 3 — Cross-Encoder Reranking
  Re-score the top candidates by reading (query + chunk) together
  More precise than bi-encoder embeddings — used as final filter

Stage 4 — Generation (Ollama)
  Build prompt with top K reranked chunks → generate answer
"""

import ollama
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from sentence_transformers import CrossEncoder
from indexer import (
    VECTORSTORE_DIR, COLLECTION_NAME, EMBED_MODEL, OLLAMA_URL,
    load_corpus, build_bm25_index, tokenize,
)


# ── Config ────────────────────────────────────────────────────────────────────

GENERATE_MODEL = "llama3.2"
TOP_K          = 5      # final chunks passed to the LLM
CANDIDATE_POOL = 20     # how many candidates gathered before reranking

# RRF smoothing constant. k=60 is the standard value used in research papers.
# It prevents top-ranked documents from dominating too heavily.
RRF_K = 60

# Cross-encoder reranker model (~80MB download on first run, then cached)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ─────────────────────────────────────────────────────────────────────────────

_reranker = None  # lazy-loaded on first use


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        print(f"\n  [Loading reranker: {RERANKER_MODEL}]")
        print(f"  First run downloads ~80MB and caches it locally.")
        print(f"  Subsequent runs use the cache (instant).")
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    embedding_fn = OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


# ── Stage 1a: Vector Search ───────────────────────────────────────────────────

def vector_search(question: str, top_k: int) -> list[dict]:
    """
    Semantic search: embed the question, find closest chunks in ChromaDB.
    Returns chunks ranked by cosine similarity (score 0→1, higher = better).
    """
    collection = get_collection()
    if collection.count() == 0:
        raise RuntimeError("Index is empty. Run: python main.py index <file>")

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "id":           f"{meta['doc_id']}__chunk_{meta['chunk_index']}",
            "text":         doc,
            "filename":     meta["filename"],
            "file_type":    meta["file_type"],
            "vector_score": round(1 - dist, 4),
        })
    return chunks


# ── Stage 1b: BM25 Keyword Search ────────────────────────────────────────────

def bm25_search(question: str, top_k: int) -> list[dict]:
    """
    Keyword search: tokenize question, score all chunks by BM25.
    Returns chunks ranked by BM25 score (higher = more keyword overlap).

    BM25 score considers:
      - Term frequency: how often the query words appear in the chunk
      - Inverse document frequency: how rare those words are across all chunks
      - Document length normalization: short chunks with many hits rank higher
    """
    corpus = load_corpus()
    if not corpus:
        return []

    bm25 = build_bm25_index(corpus)
    tokenized_query = tokenize(question)
    scores = bm25.get_scores(tokenized_query)

    scored = sorted(zip(corpus, scores), key=lambda x: x[1], reverse=True)

    chunks = []
    for doc, score in scored[:top_k]:
        chunks.append({
            "id":         doc["id"],
            "text":       doc["text"],
            "filename":   doc["filename"],
            "file_type":  doc["file_type"],
            "bm25_score": round(float(score), 4),
        })
    return chunks


# ── Stage 2: Reciprocal Rank Fusion ──────────────────────────────────────────

def reciprocal_rank_fusion(
    vector_results: list[dict],
    bm25_results:   list[dict],
    k: int = RRF_K,
) -> list[dict]:
    """
    Merge two ranked lists using RRF.

    Why rank-based instead of score-based?
      Vector scores are cosine similarities (0–1).
      BM25 scores are on a completely different scale (could be 0–50).
      You can't average them directly — the scales are incompatible.
      RRF uses only the rank position (1st, 2nd, 3rd...) which is scale-free.

    Formula:
      RRF_score(chunk) = 1/(k + rank_in_vector_list)
                       + 1/(k + rank_in_bm25_list)

    If a chunk only appears in one list, only that term is added.
    A chunk that ranks #1 in both lists gets the highest RRF score.
    """
    scores:    dict[str, float] = {}
    chunk_map: dict[str, dict]  = {}

    for rank, chunk in enumerate(vector_results, 1):
        cid = chunk["id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        chunk_map[cid] = chunk

    for rank, chunk in enumerate(bm25_results, 1):
        cid = chunk["id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        if cid not in chunk_map:
            chunk_map[cid] = chunk

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)

    merged = []
    for cid in sorted_ids:
        c = dict(chunk_map[cid])
        c["rrf_score"] = round(scores[cid], 6)
        merged.append(c)
    return merged


# ── Stage 3: Cross-Encoder Reranking ─────────────────────────────────────────

def rerank(question: str, candidates: list[dict]) -> list[dict]:
    """
    Re-score candidates by reading (question, chunk) together.

    Bi-encoder (nomic-embed-text):
      Encodes question and chunk SEPARATELY → compares vectors
      Fast, but loses nuance — doesn't see the interaction between query & text

    Cross-encoder (ms-marco-MiniLM-L-6-v2):
      Reads question and chunk TOGETHER as one input
      Understands: "Does this chunk specifically answer THIS question?"
      Slower (can't pre-compute) → only use on small candidate set (20 chunks)

    The reranker outputs a raw score (can be negative or large positive).
    We just sort by it — higher = more relevant.
    """
    model = _get_reranker()
    pairs = [(question, c["text"]) for c in candidates]
    scores = model.predict(pairs)

    for chunk, score in zip(candidates, scores):
        chunk["rerank_score"] = round(float(score), 4)

    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """
    Full hybrid retrieval with detailed logs showing every stage.
    """
    print(f"\n{'='*60}")
    print(f"[HYBRID RETRIEVAL] \"{question}\"")
    print(f"  Strategy: Vector + BM25 → RRF merge → Rerank → top {top_k}")
    print(f"{'='*60}")

    # Stage 1a
    print(f"\n── Stage 1a: Vector Search (top {CANDIDATE_POOL} by meaning) ──")
    vector_results = vector_search(question, CANDIDATE_POOL)
    for i, c in enumerate(vector_results, 1):
        preview = c["text"][:60].replace("\n", " ")
        print(f"  [{i:>2}] score={c['vector_score']} | {c['filename']} | \"{preview}...\"")

    # Stage 1b
    print(f"\n── Stage 1b: BM25 Keyword Search (top {CANDIDATE_POOL} by words) ──")
    bm25_results = bm25_search(question, CANDIDATE_POOL)
    if bm25_results:
        for i, c in enumerate(bm25_results, 1):
            preview = c["text"][:60].replace("\n", " ")
            print(f"  [{i:>2}] score={c['bm25_score']} | {c['filename']} | \"{preview}...\"")
    else:
        print("  (BM25 index empty — skipping)")

    # Stage 2
    print(f"\n── Stage 2: Reciprocal Rank Fusion ──")
    print(f"  RRF = 1/(60+rank_vector) + 1/(60+rank_bm25)")
    merged = reciprocal_rank_fusion(vector_results, bm25_results)
    candidates = merged[:CANDIDATE_POOL]

    print(f"  Top 5 after merge:")
    for i, c in enumerate(candidates[:5], 1):
        v_rank = next((r+1 for r, x in enumerate(vector_results) if x["id"] == c["id"]), "—")
        b_rank = next((r+1 for r, x in enumerate(bm25_results)   if x["id"] == c["id"]), "—")
        print(f"  [{i}] rrf={c['rrf_score']} | v_rank={v_rank} bm25_rank={b_rank} | {c['filename']}")

    # Stage 3
    print(f"\n── Stage 3: Cross-Encoder Reranking ({len(candidates)} candidates → top {top_k}) ──")
    print(f"  Reads (query + chunk) together for precise relevance scoring")
    reranked = rerank(question, candidates)

    print(f"\n  Final top {top_k} (after reranking):")
    for i, c in enumerate(reranked[:top_k], 1):
        preview = c["text"][:60].replace("\n", " ")
        print(f"  [{i}] rerank={c['rerank_score']:>7.4f} | {c['filename']} | \"{preview}...\"")

    return reranked[:top_k]


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        block = f"[Source {i}] {chunk['filename']}\n\n{chunk['text']}"
        context_blocks.append(block)
    context = "\n\n---\n\n".join(context_blocks)

    return f"""You are a helpful assistant. Answer the question using ONLY the context provided below.
Give a thorough, well-structured answer. Use bullet points or numbered lists where appropriate.
Explain all relevant details found in the context.
If the answer is not in the context, say "I don't have enough information to answer that."
Cite which source(s) you used by referencing [Source N].

Context:
{context}

Question: {question}

Answer:"""


def ask(question: str, top_k: int = TOP_K) -> dict:
    chunks = retrieve(question, top_k=top_k)
    prompt = build_prompt(question, chunks)

    print(f"\n[Generation] {GENERATE_MODEL} | {len(chunks)} chunks | {len(prompt):,} chars")
    response = ollama.chat(
        model=GENERATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response["message"]["content"]

    seen: set[str] = set()
    sources: list[dict] = []
    for c in chunks:
        if c["filename"] not in seen:
            sources.append({
                "filename":     c["filename"],
                "file_type":    c["file_type"],
                "rerank_score": c.get("rerank_score", 0),
            })
            seen.add(c["filename"])

    return {"answer": answer, "sources": sources, "chunks": chunks}
