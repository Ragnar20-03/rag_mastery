"""
retriever.py — Search + generate answers with source citations.
"""

import ollama
from indexer import get_collection, EMBED_MODEL

TOP_K          = 4
GENERATE_MODEL = "llama3.2"


def search(question: str, top_k: int = TOP_K) -> list[dict]:
    collection = get_collection()

    print(f"\n{'='*60}")
    print(f"SEARCH: {question}")
    print(f"  Embedding question ...", end=" ", flush=True)

    vec = ollama.embeddings(model=EMBED_MODEL, prompt=question)["embedding"]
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
        print(f"  score={score}  [{meta['type']}]  {meta['source']}  page {meta['page']}")
        print(f"    {doc[:100].replace(chr(10), ' ')}...")
        chunks.append({
            "text":   doc,
            "score":  score,
            "source": meta["source"],
            "page":   meta["page"],
            "type":   meta["type"],
        })

    print(f"{'='*60}")
    return chunks


def answer(question: str, top_k: int = TOP_K) -> dict:
    chunks = search(question, top_k)

    if not chunks:
        return {"answer": "No documents indexed.", "chunks": []}

    context = "\n\n".join(
        f"[Source: {c['source']} | Page {c['page']} | Type: {c['type']}]\n{c['text']}"
        for c in chunks
    )

    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
Always cite the source file and page number in your answer.
If the answer is not in the context, say "I don't have that information."

CONTEXT:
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

    return {"answer": ans, "chunks": chunks}
