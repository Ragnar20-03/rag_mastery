# Project 08 — Knowledge Graph RAG

Combines a knowledge graph with vector search. Captures relationships between entities — something embeddings alone cannot represent.

## What it does

Index documents into both a knowledge graph (entities + relationships) and ChromaDB (text chunks). When you ask a question, the system finds relevant entities in the graph, traverses their connections for related context, combines that with vector search results, and generates a richer answer than either approach alone.

## The Core Problem This Solves

Vector search finds similar text but doesn't understand relationships. If a document says "Alice manages the payments team" and "the payments team owns checkout service," vector search may not connect all three when you ask "what does Alice's team own?" A knowledge graph captures explicit connections and can traverse them: Alice → manages → payments team → owns → checkout service.

## Core Concepts

**Entity Extraction** — LLM reads each chunk and returns a JSON list of entities (people, products, systems, organizations) and relationships between them:
```json
{
  "entities": ["Alice", "Payments Team", "Checkout Service"],
  "relationships": [
    {"source": "Alice", "relation": "manages", "target": "Payments Team"},
    {"source": "Payments Team", "relation": "owns", "target": "Checkout Service"}
  ]
}
```

**Knowledge Graph (NetworkX)** — entities become nodes, relationships become directed edges with the relation type as a label. Stored as JSON via `nx.node_link_data()`.

**Hop-based traversal** — given a starting entity, traverse both outgoing and incoming edges up to N hops to collect all connected context. One hop = direct connections. Two hops = connections of connections.

**Hybrid retrieval** — for each question:
1. Find which entities in the graph match words in the question (string match on node names)
2. Traverse those nodes' neighborhoods (graph context)
3. Also run standard vector search on ChromaDB (text chunk context)
4. Combine both as context for the LLM

## Architecture

```
Document → chunk text

Step 1 (Graph):
  LLM extracts entities + relationships → NetworkX graph → save as JSON

Step 2 (Vector):
  Embed chunks → ChromaDB

Query:
  Find matching entities in graph (string match on question words)
  Traverse neighbors up to 2 hops → graph_context
  Vector search → top-K chunks → vector_context
  Combine → LLM → answer
```

## Stack

| Layer | Tool |
|-------|------|
| Graph store | NetworkX |
| Graph persistence | JSON (nx.node_link_data) |
| Embeddings | Ollama nomic-embed-text |
| Vector DB | ChromaDB |
| Generation | Ollama llama3.2 |

## How to Run

```bash
pip install -r requirements.txt

# Index a document (builds both graph + vector index)
python main.py index company_docs.pdf

# Ask relationship-aware questions
python main.py ask "what systems does the payments team own?"
python main.py ask "who is responsible for the checkout service?"

# Visualize the graph
python main.py visualize
```

## Why NetworkX over Neo4j?

Neo4j is a production graph database that requires a running server and uses Cypher query language. NetworkX is a Python library — runs in-process, no server, same graph algorithms. For learning and interviews, NetworkX lets you see every traversal in plain Python. Production systems use Neo4j or Amazon Neptune.

## Interview Insight

> "What can a knowledge graph retrieve that vector search cannot?"
>
> Explicit multi-hop relationships. If Alice manages the Payments team and the Payments team owns Checkout Service, vector search may not surface the Alice → Checkout Service connection unless that exact sentence exists somewhere. The knowledge graph captures it as edges: Alice -[manages]→ Payments Team -[owns]→ Checkout Service. A 2-hop traversal starting from "Alice" reaches "Checkout Service" directly.
