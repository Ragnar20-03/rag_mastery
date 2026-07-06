"""
retriever.py — Query → Retrieve → Generate

The final stage of the RAG pipeline:
  1. Embed the user's question (same model used for indexing)
  2. Find the top-K most similar chunks in ChromaDB
  3. Build a prompt that puts those chunks as "context"
  4. Generate an answer using a local LLM via Ollama
  5. Return the answer + source URLs (citations)
"""

import ollama
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

# ── Config ────────────────────────────────────────────────────────────────────

EMBED_MODEL     = "nomic-embed-text"   # MUST match the model used in indexer.py
GENERATE_MODEL  = "llama3.2"
OLLAMA_URL      = "http://localhost:11434"
OLLAMA_URL      = "http://localhost:11434"
VECTORSTORE_DIR = "./vectorstore"
COLLECTION_NAME = "website_docs"
TOP_K           = 5                    # how many chunks to retrieve per query

# ─────────────────────────────────────────────────────────────────────────────


def get_collection() -> chromadb.Collection:
    """
    Open the same collection we indexed into.

    Critical: we must use the SAME embedding model here as in indexer.py.
    If the question is embedded with model A but the chunks were embedded
    with model B, the vectors live in different geometric spaces —
    similarity scores would be meaningless.
    """
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    embedding_fn = OllamaEmbeddingFunction(
        url=OLLAMA_URL,
        model_name=EMBED_MODEL,
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """
    Semantic search: embed the question, find the closest chunks.

    How it works:
      - ChromaDB embeds the question using the same OllamaEmbeddingFunction
      - It searches the HNSW index for vectors close to the question vector
      - "Close" = high cosine similarity = semantically similar meaning
      - Returns the top_k closest chunks with their text, metadata, distances

    Distance vs similarity:
      ChromaDB returns a cosine *distance* (0 = identical, 2 = opposite).
      We convert: similarity = 1 - distance  (so 1 = identical, -1 = opposite)
      Higher score = more relevant.

    min(top_k, collection.count()):
      If only 3 chunks exist, asking for 5 would error. We cap it.
    """
    collection = get_collection()

    if collection.count() == 0:
        raise RuntimeError(
            "The index is empty. Run: python main.py index <URL>"
        )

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
            "text":  doc,
            "url":   meta["url"],
            "title": meta.get("title", ""),
            "score": round(1 - dist, 4),
        })

    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    """
    Assemble the RAG prompt.

    Core insight: the LLM has no tools. It cannot search or browse.
    All it can do is read what we give it and generate text.
    We "augment" it by pre-packing the relevant information into the prompt.

    Prompt structure:
      - Role instruction: "answer from this context only"
      - Context blocks: one per retrieved chunk, labeled with source
      - The actual question

    Why "answer ONLY from the context"?
      Without this constraint, the LLM might use its training knowledge
      to answer questions that aren't actually in the indexed content.
      We want answers grounded in the site we indexed, not general knowledge.

    Why label each source [Source 1], [Source 2]?
      So the LLM can write "According to Source 2..." and we can map that
      back to a URL for the citation.
    """
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        block = f"[Source {i}] {chunk['title']}\nURL: {chunk['url']}\n\n{chunk['text']}"
        context_blocks.append(block)

    context = "\n\n---\n\n".join(context_blocks)

    return f"""You are a helpful assistant. Answer the question using ONLY the context provided below.
Give a thorough, well-structured answer. Use bullet points or numbered lists where appropriate.
Explain all relevant details found in the context — do not summarize too briefly.
If the answer is not present in the context, say "I don't have enough information to answer that."
Cite which source(s) you used by referencing [Source N].

Context:
{context}

Question: {question}

Answer:"""


def ask(question: str) -> dict:
    """
    Full RAG pipeline for one question.

    Returns:
      {
        "answer":  str,           — the generated answer
        "sources": list[dict],    — deduplicated source URLs with relevance scores
        "chunks":  list[dict],    — raw retrieved chunks (useful for debugging)
      }

    Why deduplicate sources?
      We might retrieve 3 chunks from the same URL (same page, different sections).
      The answer should cite that URL once, not three times.
    """
    chunks = retrieve(question)
    prompt = build_prompt(question, chunks)

    response = ollama.chat(model=GENERATE_MODEL, messages=[{"role": "user", "content": prompt}])
    answer = response["message"]["content"]

    # Deduplicate sources: keep first occurrence of each URL
    seen_urls: set[str] = set()
    sources: list[dict] = []
    for chunk in chunks:
        if chunk["url"] not in seen_urls:
            sources.append({
                "url":   chunk["url"],
                "title": chunk["title"],
                "score": chunk["score"],
            })
            seen_urls.add(chunk["url"])

    return {"answer": answer, "sources": sources, "chunks": chunks}
