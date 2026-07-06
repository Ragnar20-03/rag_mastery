"""
retriever.py — Full pipeline: route → retrieve → generate final answer.

Combines SQL result and/or RAG chunks into one context,
then calls the LLM to produce the final answer.
"""

import ollama

from router import route
from sql_agent import answer_with_sql
from rag import search_docs

GENERATE_MODEL = "llama3.2"


def build_prompt(question: str, sql_result: dict | None, rag_chunks: list[dict]) -> str:
    context_parts = []

    if sql_result:
        context_parts.append(
            f"DATABASE RESULT:\n"
            f"SQL Query: {sql_result['sql']}\n"
            f"Result:\n{sql_result['formatted']}"
        )

    if rag_chunks:
        doc_context = "\n\n".join(
            f"[{c['filename']}]\n{c['text']}" for c in rag_chunks
        )
        context_parts.append(f"POLICY DOCUMENTS:\n{doc_context}")

    context = "\n\n" + ("="*40 + "\n").join(context_parts)

    return f"""You are a helpful store assistant. Answer the question using ONLY the context below.

Rules:
- Be clear and concise
- Cite which source you used (database or document name)
- If the context does not contain the answer, say "I don't have that information"

CONTEXT:
{context}

Question: {question}

Answer:"""


def ask(question: str, top_k: int = 3) -> dict:
    """
    Full pipeline:
      1. Route the question → SQL / RAG / BOTH
      2. Run the appropriate path(s)
      3. Build combined prompt
      4. Generate final answer

    Returns dict with all intermediate results for the UI to display.
    """
    print(f"\n{'='*60}")
    print(f"QUESTION: {question}")
    print(f"{'='*60}")

    decision   = route(question)
    sql_result = None
    rag_chunks = []

    if decision in ("SQL", "BOTH"):
        try:
            sql_result = answer_with_sql(question)
        except Exception as e:
            print(f"  SQL path failed: {e} — falling back to RAG only")
            sql_result = None

    if decision in ("RAG", "BOTH"):
        rag_chunks = search_docs(question, top_k=top_k)

    prompt = build_prompt(question, sql_result, rag_chunks)

    print(f"\n{'='*60}")
    print(f"GENERATING FINAL ANSWER")
    print(f"  Model  : {GENERATE_MODEL}")
    print(f"  Path   : {decision}")
    if sql_result:
        print(f"  SQL    : {sql_result['sql']}")
    print(f"  RAG chunks : {len(rag_chunks)}")
    print(f"{'='*60}")

    response = ollama.chat(
        model=GENERATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response["message"]["content"]

    print(f"\n── ANSWER ──\n{answer}\n{'='*60}\n")

    return {
        "answer":     answer,
        "route":      decision,
        "sql_result": sql_result,
        "rag_chunks": rag_chunks,
    }
