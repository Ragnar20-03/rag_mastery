"""
retriever.py — Query → Retrieve → Generate

New in Project 3:
  - Metadata filtering: optionally restrict search to one file_type
    ("only search PDFs", "only search markdown files")
  - Detailed retrieval logs: shows every retrieved chunk, its score,
    which document it came from, and a text preview
"""

import ollama
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from indexer import VECTORSTORE_DIR, COLLECTION_NAME, EMBED_MODEL, OLLAMA_URL

GENERATE_MODEL = "llama3.2"
TOP_K          = 5


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    embedding_fn = OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def retrieve(question: str, top_k: int = TOP_K, file_type: str = None) -> list[dict]:
    """
    Semantic search with optional metadata filtering.

    What metadata filtering does:
      Normally ChromaDB searches ALL chunks.
      With file_type="pdf", it only searches chunks where file_type == "pdf".
      The embedding search still works the same way — but only within that subset.

    Why this matters:
      Imagine your index has 500 chunks from HR docs (PDF) and 300 chunks from
      technical specs (MD). If someone asks "what is the vacation policy?",
      you probably don't want technical spec chunks polluting the results.
      Filter to file_type="pdf" and only HR docs are considered.

    Score interpretation:
      1.0 = identical meaning (perfect match)
      0.8+ = highly relevant
      0.6-0.8 = somewhat relevant
      <0.5 = the retriever is reaching — answer may be unreliable
    """
    collection = get_collection()

    if collection.count() == 0:
        raise RuntimeError("Index is empty. Add documents first.")

    print(f"\n{'='*60}")
    print(f"[Retrieval] \"{question}\"")
    print(f"  top_k     : {top_k}  (returning {top_k} most similar chunks)")
    print(f"  filter    : file_type={file_type!r}" if file_type else "  filter    : none (searching all documents)")
    print(f"  Method    : cosine similarity via HNSW index")
    print(f"{'='*60}")

    query_kwargs = dict(
        query_texts=[question],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    if file_type:
        query_kwargs["where"] = {"file_type": file_type}

    results = collection.query(**query_kwargs)

    chunks = []
    print(f"\n  Chunks retrieved (ranked by relevance):")
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ), 1):
        score = round(1 - dist, 4)
        preview = doc[:80].replace("\n", " ")
        print(f"\n  [{i}] score={score}  |  {meta['filename']}  |  chunk #{meta['chunk_index']}")
        print(f"       \"{preview}...\"")
        chunks.append({
            "text":      doc,
            "filename":  meta["filename"],
            "file_type": meta["file_type"],
            "score":     score,
        })

    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    """
    Pack retrieved chunks into the LLM prompt.
    Each chunk is labeled [Source N] so the LLM can cite it.
    """
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        block = f"[Source {i}] File: {chunk['filename']}\n\n{chunk['text']}"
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


def ask(question: str, top_k: int = TOP_K, file_type: str = None) -> dict:
    """Full RAG pipeline for one question."""
    chunks = retrieve(question, top_k=top_k, file_type=file_type)
    prompt = build_prompt(question, chunks)

    print(f"\n[Generation]")
    print(f"  Model          : {GENERATE_MODEL}")
    print(f"  Chunks in prompt: {len(chunks)}")
    print(f"  Prompt length  : {len(prompt):,} chars")
    print(f"  Generating answer...")

    response = ollama.chat(model=GENERATE_MODEL, messages=[{"role": "user", "content": prompt}])
    answer = response["message"]["content"]

    seen: set[str] = set()
    sources: list[dict] = []
    for chunk in chunks:
        if chunk["filename"] not in seen:
            sources.append({
                "filename":  chunk["filename"],
                "file_type": chunk["file_type"],
                "score":     chunk["score"],
            })
            seen.add(chunk["filename"])

    return {"answer": answer, "sources": sources, "chunks": chunks}
