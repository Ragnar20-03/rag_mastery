"""
router.py — Decides which path to use for a question.

SQL  → question needs real data from the database
       e.g. counts, totals, specific records, rankings
RAG  → question needs policy/document knowledge
       e.g. return policy, shipping info, FAQ
BOTH → question needs both
       e.g. "did user Alice follow the return policy for her last order?"
"""

import ollama

GENERATE_MODEL = "llama3.2"


def route(question: str) -> str:
    """
    Ask the LLM to classify the question.
    Returns one of: "SQL", "RAG", "BOTH"
    """
    prompt = f"""You are a routing assistant for a store Q&A system.

The system has two data sources:
1. SQL DATABASE — contains: users, orders, order_items, products (actual records and numbers)
2. DOCUMENTS    — contains: return policy, shipping policy, FAQ (written policies and rules)

Classify the question below into ONE of these categories:
- SQL  : needs data from the database (counts, totals, names, dates, rankings)
- RAG  : needs information from policy documents (rules, procedures, policies)
- BOTH : needs both database data and policy information

Reply with ONLY one word: SQL, RAG, or BOTH

Question: {question}

Category:"""

    response = ollama.chat(
        model=GENERATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    decision = response["message"]["content"].strip().upper()

    # Clean up — LLM sometimes adds punctuation
    for word in ["SQL", "RAG", "BOTH"]:
        if word in decision:
            decision = word
            break
    else:
        decision = "BOTH"   # safe default

    print(f"\n  ROUTER decision: {decision}")
    return decision
