"""
retriever.py — Hybrid retrieval: graph traversal + vector search → answer.

For every question:
  Graph path  → find entities mentioned → traverse connections → relationship facts
  Vector path → embed question → find similar chunks → raw text context
  Combined    → both sent to LLM → final answer
"""

import ollama
from indexer import get_collection, EMBED_MODEL
from graph_store import load_graph, graph_context

TOP_K          = 4
GENERATE_MODEL = "llama3.2"


def vector_search(question: str, top_k: int = TOP_K) -> list[dict]:
    collection = get_collection()

    print(f"\n  VECTOR SEARCH")
    print(f"  Embedding question ...", end=" ", flush=True)
    vec = ollama.embeddings(model=EMBED_MODEL, prompt=question)["embedding"]
    print(f"✓")

    result = collection.query(
        query_embeddings=[vec],
        n_results=min(top_k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        score = round(1 - dist, 4)
        print(f"  score={score}  {meta['source']}  chunk {meta['chunk']}")
        chunks.append({"text": doc, "score": score, "source": meta["source"]})

    return chunks


def ask(question: str, top_k: int = TOP_K) -> dict:
    """
    Full hybrid pipeline:
      1. Graph traversal  → relationship facts
      2. Vector search    → relevant text chunks
      3. Combine both     → LLM generates answer
    """
    print(f"\n{'='*60}")
    print(f"QUESTION: {question}")
    print(f"{'='*60}")

    G = load_graph()

    # ── Graph path ────────────────────────────────────────────────────────────
    graph_ctx = graph_context(G, question, hops=2)

    # ── Vector path ───────────────────────────────────────────────────────────
    chunks = vector_search(question, top_k)

    # ── Build combined prompt ─────────────────────────────────────────────────
    vector_ctx = "\n\n".join(
        f"[{c['source']}]\n{c['text']}" for c in chunks
    )

    context_parts = []
    if graph_ctx:
        context_parts.append(graph_ctx)
    if vector_ctx:
        context_parts.append(f"DOCUMENT CONTEXT:\n{vector_ctx}")

    context = "\n\n".join(context_parts) if context_parts else "No context found."

    prompt = f"""You are a helpful knowledge assistant.
Answer the question using ONLY the context below.
Cite relationships from the knowledge graph and document sources where relevant.
If the answer is not in the context, say "I don't have that information."

{context}

Question: {question}
Answer:"""

    print(f"\n  Generating answer with {GENERATE_MODEL} ...")
    response = ollama.chat(
        model=GENERATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    ans = response["message"]["content"]
    print(f"\n── ANSWER ──\n{ans}\n{'='*60}\n")

    return {
        "answer":      ans,
        "graph_facts": graph_ctx,
        "chunks":      chunks,
    }
