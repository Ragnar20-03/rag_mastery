# Project 09 — Agentic RAG

An AI agent that reasons about which tool to use, uses it, observes the result, and repeats — until it reaches a final answer. No hardcoded routing.

## What it does

Ask any question. The agent decides at runtime whether to search policy documents, query the database, or check the schema — then chains multiple tool calls if needed. It thinks step by step, just like a human analyst would.

## The Difference from Project 06

Project 06 had a hardcoded router: LLM classifies → SQL path or RAG path. The route was decided once and fixed.

Project 09 has an **agent loop**: the LLM reasons at each step, picks a tool, sees the result, then decides what to do next. It might search docs first, then realize it needs database data, then combine both. The sequence isn't predetermined.

## Core Concepts

**ReAct Pattern** — Reason → Act → Observe loop:
```
Thought: I need to find how many orders Alice placed
Action: run_sql
Action Input: how many orders did Alice place?
Observation: Alice placed 7 orders
Thought: I also need the return policy since the question asked about returns
Action: search_docs
Action Input: return policy
Observation: Customers have 30 days to return...
Thought: I have enough information now
Final Answer: Alice placed 7 orders. The return window is 30 days.
```

**Tools** — Python functions with docstrings the LLM reads to decide when to use them:

```python
@tool
def search_docs(query: str) -> str:
    """Search policy documents for return policy, shipping info, FAQs.
    Do NOT use this for questions about specific users, order counts, 
    or any data that lives in the database."""
    ...

@tool
def run_sql(question: str) -> str:
    """Query the store database to get actual data — counts, totals, 
    specific customer records, order history."""
    ...
```

**Manual ReAct loop** — no LangChain. A `for` loop runs up to `MAX_ITERATIONS` times:
1. Build prompt: system instructions + tool descriptions + conversation so far
2. Call LLM
3. Parse output for `Action: <tool_name>` and `Action Input: <input>` or `Final Answer: <answer>`
4. If action: execute tool, append `Observation: <result>` to conversation history
5. If final answer: return it
6. Repeat

**Tool descriptions are the interface** — the LLM never sees the tool's code, only its docstring. Writing good docstrings (including what NOT to use the tool for) is the most important part of building a reliable agent.

## Architecture

```
Question
    ↓
Agent loop (max 5 iterations):
  Build prompt = system_prompt + tool_descriptions + conversation_history
  LLM responds
      ↓
  Parse response:
    "Action: X" + "Action Input: Y" → execute tool X with input Y
                                    → add Observation to history
                                    → next iteration
    "Final Answer: Z" → return Z
```

## Tools Available

| Tool | Description |
|------|-------------|
| `search_docs` | Vector search on policy/FAQ documents |
| `run_sql` | Text-to-SQL on the SQLite store database |
| `get_schema` | Returns the database schema |

## Stack

| Layer | Tool |
|-------|------|
| Agent loop | Manual Python (no LangChain) |
| Tool calling | `@tool` decorator + regex parsing |
| Vector search | ChromaDB + Ollama nomic-embed-text |
| Database | SQLite |
| Generation | Ollama llama3.2 |

## How to Run

```bash
pip install -r requirements.txt

# Setup database + index policy docs
python main.py setup

# Ask questions — agent decides how to answer
python main.py ask "how many orders did Alice place?"
python main.py ask "what is our return policy?"
python main.py ask "how many orders were returned and what is the return window?"
```

## Why Build Without LangChain?

LangChain abstracts the loop — you define tools and it runs the ReAct cycle for you. Building it manually shows every step: the prompt construction, the regex parsing of LLM output, the observation injection, and the iteration limit. This is what LangChain does internally. Understanding it manually means you can debug it, modify it, and interview-explain it confidently.

## Interview Insight

> "How does an AI agent decide which tool to call?"
>
> The LLM reads tool descriptions (their docstrings) and the current question. It reasons about which tool's description best matches what it needs. It then outputs a structured response with `Action: tool_name` and `Action Input: query`. The agent framework parses this with regex, executes the function, and appends the result as an `Observation`. The LLM sees the observation and decides whether it has enough to answer or needs another tool. The entire loop is just repeated LLM calls with a growing conversation history.
