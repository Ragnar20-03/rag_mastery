# Project 4: Hybrid Search — Notes

---

## Best Use Cases for Hybrid Search

Hybrid search shines whenever your system needs to handle BOTH specific identifiers AND conceptual questions.

### The Perfect Example: Legal / Compliance Documents

A law firm uploads contracts, policies, regulations. Users ask two very different types of questions:

| Question Type | Example | Best Method |
|--------------|---------|-------------|
| Specific reference | "What does Section 4.2(b) say?" | BM25 — finds exact string |
| Specific name | "Find clauses mentioning Roshan Patil" | BM25 — exact keyword |
| Conceptual | "What are the termination conditions?" | Vector — understands meaning |
| Paraphrase | "When can the contract be ended early?" | Vector — no exact keyword match |

Pure vector search fails the first two. Pure BM25 fails the last two. Hybrid handles all four.

### Other Strong Use Cases

| Domain | BM25 wins for | Vector wins for |
|--------|--------------|----------------|
| Medical records | Drug codes `ICD-10: J45.50`, patient IDs | "What are asthma treatment options?" |
| E-commerce | `SKU-4829-X`, `iPhone 15 Pro 256GB` | "Best phone for photography under $500" |
| Codebase search | `TypeError: cannot read property` | "How does authentication work?" |
| Customer support | Ticket ID `#84729`, order number | "How do I reset my password?" |
| HR / Compliance | `Form HR-101`, `Policy Section 7b` | "What is the maternity leave policy?" |

### Interview Answer

> "Hybrid search is the standard in any production RAG system where users mix specific lookups (names, codes, IDs, references) with conceptual questions. Pure vector search misses exact matches; pure BM25 misses paraphrases and synonyms. Almost every enterprise knowledge base needs both."

---

## Why Pure Vector Search Is Not Enough

In Projects 1–3 we only used **vector/semantic search**.

It works by converting text into numbers (embeddings) and finding chunks that are "close" in meaning.

**The problem:** Vector search understands meaning but struggles with exact matches.

Example:
- Query: `"RFC 2616"`
- Vector search: sees "RFC 2616" as just letters and numbers, returns vaguely HTTP-related chunks
- BM25: finds the exact string "RFC 2616" instantly

More examples where vector search fails:
- Person names: "Roshan Patil" — embedding model has no special understanding of this
- Product codes: "SKU-4829-X"
- Legal references: "Section 42(b)"
- Version numbers: "Python 3.11.4"

---

## What is BM25?

BM25 = **Best Match 25**. It is a keyword-based ranking algorithm.

It was invented in the 1990s and is used inside **Google Search**, **Elasticsearch**, and **Lucene** to this day. It's one of the most battle-tested search algorithms ever built.

**How it works (intuition, not math):**

When you search for "vacation policy", BM25 looks at every chunk and asks:
1. Does this chunk contain the words "vacation" and "policy"?
2. How many times do those words appear? (more = more relevant)
3. How long is the chunk? (a 50-word chunk with 2 hits is more relevant than a 5000-word chunk with 2 hits)
4. How rare are these words across ALL chunks? (rare words are more meaningful)

The rarity part is called **IDF (Inverse Document Frequency)**:
- If "the" appears in every chunk → low IDF → almost ignored
- If "vacation" appears in only 2 chunks → high IDF → very important signal

**BM25 vs TF-IDF:**
BM25 is an improved version of TF-IDF (Term Frequency - Inverse Document Frequency). BM25 adds length normalization and a saturation function so that repeating a word 100 times doesn't make it 100x more relevant.

---

## What is Hybrid Search?

Hybrid Search = **Vector Search + BM25** running in parallel on the same query.

```
Query
  ├── Vector Search → [chunk3, chunk7, chunk1, chunk9, chunk2]  (ranked by meaning)
  └── BM25 Search   → [chunk7, chunk2, chunk5, chunk3, chunk8]  (ranked by keywords)
                              ↓
                   Merge with RRF (see below)
                              ↓
              [chunk7, chunk3, chunk2, chunk1, chunk5]  (final ranked list)
```

The final list benefits from BOTH signals:
- chunk7 ranked high by BOTH methods → very confident it's relevant
- chunk3 ranked high by vector but low by BM25 → still useful (semantic match)
- chunk2 ranked high by BM25 but low by vector → still useful (keyword match)

---

## Reciprocal Rank Fusion (RRF)

RRF is the formula used to merge two ranked lists into one.

**Intuition:** Instead of using raw scores (which are on different scales — cosine similarity vs BM25 score), RRF uses only the **rank position**.

Formula for each chunk:
```
RRF_score = 1/(k + rank_in_vector_list) + 1/(k + rank_in_bm25_list)
```
where `k = 60` (a constant that prevents top-ranked items from dominating too much)

**Example:**
- chunk7 is rank 1 in vector list, rank 1 in BM25 list
  → RRF = 1/(60+1) + 1/(60+1) = 0.0164 + 0.0164 = **0.0328** (highest)
- chunk3 is rank 2 in vector, rank 4 in BM25
  → RRF = 1/(60+2) + 1/(60+4) = 0.0161 + 0.0156 = **0.0317**
- chunk5 is rank 10 in vector, rank 3 in BM25
  → RRF = 1/(60+10) + 1/(60+3) = 0.0143 + 0.0159 = **0.0302**

Higher RRF score = higher in the final merged list.

**Why not just average the scores directly?**
Vector search returns cosine similarity (0 to 1). BM25 returns a completely different scale (could be 0 to 50). Averaging them directly would give BM25 too much or too little weight. RRF normalizes everything to rank positions.

---

## What is a Reranker?

After RRF gives us a merged list of say 20 chunks, a **reranker** looks at each chunk more carefully and re-scores them.

**Two-stage retrieval:**
```
Stage 1 (fast, approximate): Vector + BM25 → top 20 candidates
Stage 2 (slow, precise):     Reranker → picks best 5 from those 20
```

**What is a Cross-Encoder reranker?**

A regular embedding model encodes the query and the chunk **separately**, then compares the vectors. It never "sees" them together.

A Cross-Encoder takes the query AND chunk **together** as one input and outputs a relevance score. Because it sees both at the same time, it can understand:
- "Does this chunk actually answer the specific question?"
- "Is the chunk relevant in context, not just in meaning?"

This is much more accurate but also much slower — that's why we only apply it to the top 20 candidates, not all 500 chunks.

**Popular reranker models:**
- `cross-encoder/ms-marco-MiniLM-L-6-v2` (fast, free, runs locally)
- Cohere Rerank API (paid, very accurate)
- Jina Reranker (free tier available)

---

## Full Hybrid Search Pipeline

```
Documents
    ↓
Indexing (done once):
  ├── Embed each chunk → store in ChromaDB (for vector search)
  └── Index each chunk with BM25 → store in memory/disk (for keyword search)

Query time:
    ↓
User asks a question
    ↓
  ├── Vector Search → top 20 by cosine similarity
  └── BM25 Search   → top 20 by keyword score
    ↓
RRF Merge → top 20 combined candidates
    ↓
Cross-Encoder Reranker → re-scores all 20
    ↓
Top 5 chunks (highest reranker scores)
    ↓
Build prompt with 5 chunks as context
    ↓
Ollama llama3.2 → Answer
```

---

## Libraries Used

| Library | Role | Alternative |
|---------|------|-------------|
| `rank_bm25` | BM25 implementation in Python | `elasticsearch`, `whoosh` |
| `sentence-transformers` | Cross-encoder reranker model | Cohere Rerank API, Jina |
| `chromadb` | Vector search (same as before) | Qdrant, Pinecone, Weaviate |

**Why `rank_bm25`?**
Pure Python, no server needed, easy to understand. In production you'd use Elasticsearch for BM25 because it handles millions of documents and distributed search. For learning, `rank_bm25` is perfect.

**Why `sentence-transformers` for reranking?**
It has the `CrossEncoder` class built in, runs locally, and the `ms-marco-MiniLM-L-6-v2` model is specifically trained for passage reranking tasks.

---

## How Chunk IDs Connect ChromaDB and BM25

When a chunk is created it gets a unique ID: `doc_uuid__chunk_N`

Example: `abc123__chunk_1`
- `abc123` = UUID of the document
- `chunk_1` = position of this chunk in that document

This same chunk gets stored in TWO places with the SAME id:

**ChromaDB:**
```
id:     "abc123__chunk_1"
vector: [0.21, -0.54, 0.87, ...]   ← 768 numbers from Ollama (not human readable)
text:   "Section 4: Termination..."  ← original text also kept
```

**corpus.pkl (BM25):**
```
id:   "abc123__chunk_1"
text: "Section 4: Termination..."   ← just raw text, no numbers
```

The `0.21, -0.54, 0.87...` mean nothing to humans. They are Ollama's mathematical representation of the meaning of that text. ChromaDB only uses them to compare angles between vectors.

At search time both systems return results using the same ID:
```
Vector search → "abc123__chunk_1"  score=0.568
BM25 search   → "abc123__chunk_1"  score=2.57
```

RRF sees the same ID in both lists → knows it's the same chunk → adds both scores:
```python
scores["abc123__chunk_1"] += 1/(60 + rank_in_vector)
scores["abc123__chunk_1"] += 1/(60 + rank_in_bm25)
```

The ID is the bridge between the two storage systems.

---

## Interview Questions & Answers

**Q: What is the difference between vector search and BM25?**
> Vector search finds semantically similar chunks — it understands meaning. BM25 finds chunks with matching keywords — it's exact and fast. Vector search struggles with proper nouns and IDs; BM25 struggles with paraphrasing and synonyms.

**Q: What is Reciprocal Rank Fusion?**
> RRF is a rank-based fusion formula that merges multiple ranked lists into one. It uses rank positions instead of raw scores, which avoids the problem of different scoring scales across different retrieval methods.

**Q: What is a Cross-Encoder and why is it different from a bi-encoder?**
> A bi-encoder (like nomic-embed-text) encodes the query and document separately and compares the resulting vectors. A cross-encoder takes both together as a single input and outputs a relevance score directly. Cross-encoders are more accurate because they can model the interaction between query and document, but they are too slow to run on every document — so we use them in a second-stage reranking step on a small candidate set.

**Q: When would you use hybrid search in production?**
> When your knowledge base contains a mix of conceptual content (where vector search excels) and specific identifiers like names, codes, or references (where keyword search excels). Almost every real-world enterprise RAG system uses hybrid search for this reason.

**Q: What is the k constant in RRF?**
> k=60 is a smoothing constant that prevents the top-ranked documents from dominating too heavily. It was empirically found to work well across many datasets. Changing it slightly (50-70) rarely makes a significant difference.
