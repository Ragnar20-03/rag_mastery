"""
query.py — Retrieval + Generation Pipeline

Fully local — no API keys, no rate limits, no internet required.
  Embedding (retrieval) → Ollama / nomic-embed-text
  Generation (answers)  → Ollama / llama3.2
"""

import os
import ollama
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL     = "nomic-embed-text"   # must match ingest.py
CHAT_MODEL      = "llama3.2"           # local generation model
OLLAMA_URL      = "http://localhost:11434"
TOP_K           = 4                    # chunks to retrieve per question
VECTORSTORE_DIR = "./vectorstore"
COLLECTION_NAME = "pdf_docs"
# ─────────────────────────────────────────────────────────────────────────────


def get_collection() -> chromadb.Collection:
    """Load the existing ChromaDB collection using Ollama embeddings."""
    chroma_client = chromadb.PersistentClient(path=VECTORSTORE_DIR)

    embedding_fn = OllamaEmbeddingFunction(
        url=OLLAMA_URL,
        model_name=EMBED_MODEL,
    )

    return chroma_client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )


def retrieve(question: str, collection: chromadb.Collection) -> list[dict]:
    """
    Embed the question locally and find the TOP_K most similar chunks.
    Ollama embeds the question — same model as ingest, so vectors are comparable.
    """
    results = collection.query(
        query_texts=[question],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "page": results["metadatas"][0][i]["page"],
            "source": results["metadatas"][0][i]["source"],
            "similarity": round(1 - results["distances"][0][i], 3),
        })

    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Combine retrieved chunks + question into one prompt string."""
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Context {i}] (Source: {chunk['source']}, Page {chunk['page']})\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    return f"""You are a precise document assistant. Answer the question using ONLY the context provided below.

Rules:
- If the answer is in the context, answer clearly and cite which Context number(s) you used.
- If the answer is NOT in the context, say: "I couldn't find this information in the document."
- Do not use any outside knowledge. Stick strictly to the context.
- Keep your answer concise but complete.

Context:
{context}

Question: {question}

Answer:"""


def ask(question: str, collection: chromadb.Collection) -> dict:
    """Full RAG query: retrieve with Ollama, generate with Gemini."""

    # Step 1: Retrieve relevant chunks (Ollama, local)
    chunks = retrieve(question, collection)

    # Step 2: Build prompt
    prompt = build_prompt(question, chunks)

    # Step 3: Generate answer locally via Ollama — no API key, no limits
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "answer": response["message"]["content"],
        "sources": chunks,
    }


def print_result(question: str, result: dict):
    print("\n" + "="*60)
    print(f"Q: {question}")
    print("="*60)
    print(f"\nA: {result['answer']}")
    print("\n--- Sources retrieved ---")
    for i, chunk in enumerate(result["sources"], 1):
        print(f"\n[{i}] {chunk['source']} | Page {chunk['page']} | Similarity: {chunk['similarity']}")
        print(f"    \"{chunk['text'][:120]}...\"")
    print("="*60 + "\n")


if __name__ == "__main__":
    if not os.path.exists(VECTORSTORE_DIR):
        print("No vectorstore found. Run ingest.py first.")
        print("  python ingest.py data/your_document.pdf")
        exit(1)

    collection = get_collection()
    print(f"Loaded collection with {collection.count()} chunks.")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        result = ask(question, collection)
        print_result(question, result)
