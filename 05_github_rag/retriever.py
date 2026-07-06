"""
retriever.py — Search the code index and generate answers.

Vector search returns code chunks sorted by semantic similarity.
The answer cites exact file paths and line numbers so the developer
can jump straight to the relevant code.
"""

import os
import ollama

from indexer import get_collection, EMBED_MODEL

TOP_K          = 5
GENERATE_MODEL = "llama3.2"


def _embed(text: str) -> list[float]:
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def search(question: str, top_k: int = TOP_K,
           language: str = None, chunk_type: str = None) -> list[dict]:
    """
    Embed the question and find the most similar code chunks.

    Optional filters:
      language   — "python", "javascript", etc.
      chunk_type — "function", "class", "method", "snippet"
    """
    collection = get_collection()

    print(f"\n{'='*60}")
    print(f"VECTOR SEARCH")
    print(f"  Question  : {question}")
    print(f"  TOP_K     : {top_k}")
    if language:
        print(f"  Filter    : language = {language}")
    if chunk_type:
        print(f"  Filter    : type = {chunk_type}")
    print(f"  Embedding question ...", end=" ", flush=True)

    query_vec = _embed(question)
    print(f"✓  [{len(query_vec)}-dim vector]")

    # Build optional where clause
    where = {}
    if language and chunk_type:
        where = {"$and": [{"language": {"$eq": language}},
                           {"type":     {"$eq": chunk_type}}]}
    elif language:
        where = {"language": {"$eq": language}}
    elif chunk_type:
        where = {"type": {"$eq": chunk_type}}

    kwargs = dict(
        query_embeddings=[query_vec],
        n_results=min(top_k, collection.count() or 1),
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    result = collection.query(**kwargs)

    chunks = []
    print(f"\n  ── Retrieved chunks ──────────────────────────────────")
    for i, (doc, meta, dist) in enumerate(
        zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    ):
        score = round(1 - dist, 4)   # cosine distance → similarity
        rel_path = os.path.relpath(meta["file_path"])
        print(f"  [{i+1}] score={score}  [{meta['type']}] {meta['name']}")
        print(f"       {rel_path}  lines {meta['start_line']}–{meta['end_line']}")
        preview = doc[:80].replace("\n", "↵ ")
        print(f"       {preview}...")
        chunks.append({
            "text":       doc,
            "score":      score,
            "name":       meta["name"],
            "type":       meta["type"],
            "language":   meta["language"],
            "file_path":  meta["file_path"],
            "start_line": meta["start_line"],
            "end_line":   meta["end_line"],
        })

    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, c in enumerate(chunks, 1):
        rel = os.path.relpath(c["file_path"])
        context_parts.append(
            f"[Source {i}] {rel}  ({c['type']}: {c['name']}, "
            f"lines {c['start_line']}–{c['end_line']})\n"
            f"```{c['language']}\n{c['text']}\n```"
        )

    context = "\n\n".join(context_parts)

    return f"""You are an expert code assistant. Answer the developer's question using ONLY the code shown below.

Rules:
- Always cite the source: file name + function/class name + line numbers.
- Give a thorough, well-structured answer.
- If code spans multiple files, explain how they relate.
- If the answer is not in the context, say "This is not in the indexed codebase."

=== CODE CONTEXT ===
{context}
===================

Question: {question}

Answer:"""


def retrieve_and_answer(question: str, top_k: int = TOP_K,
                        language: str = None, chunk_type: str = None) -> str:
    """Full pipeline: embed → search → generate."""
    chunks = search(question, top_k, language, chunk_type)

    if not chunks:
        return "No relevant code found. Index a codebase first."

    prompt = build_prompt(question, chunks)

    print(f"\n{'='*60}")
    print(f"GENERATING ANSWER")
    print(f"  Model          : {GENERATE_MODEL}")
    print(f"  Chunks used    : {len(chunks)}")
    print(f"  Prompt length  : {len(prompt)} chars")
    print(f"{'='*60}")

    response = ollama.chat(
        model=GENERATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response["message"]["content"]

    print(f"\n── ANSWER ──\n{answer}\n{'='*60}\n")
    return answer
