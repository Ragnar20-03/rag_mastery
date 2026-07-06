"""
agent.py — Manual ReAct loop. No LangChain needed.

This is exactly what LangChain does internally — we just wrote it ourselves.
Now you can see every step clearly instead of it being hidden inside a framework.

Loop:
  1. Build prompt with tool descriptions
  2. Call LLM
  3. Parse LLM output → find Action + Action Input
  4. Call the tool function
  5. Add result as Observation
  6. Repeat until LLM writes "Final Answer:"
"""

import re
import ollama
from tools import search_docs, run_sql, get_schema

GENERATE_MODEL = "llama3.2"
MAX_ITERATIONS = 8

# ── Tool registry ─────────────────────────────────────────────────────────────
# Maps tool name (string) → actual Python function
# When LLM says "Action: run_sql", we look up "run_sql" here and call it.

TOOLS = {
    "search_docs": search_docs,
    "run_sql":     run_sql,
    "get_schema":  get_schema,
}

# ── Tool descriptions (built from docstrings) ─────────────────────────────────
# This is what LangChain's @tool decorator + {tools} placeholder does automatically.
# We build it manually here so you can see it.

TOOL_DESCRIPTIONS = "\n\n".join([
    f"Tool: {name}\nDescription: {fn.__doc__.strip()}"
    for name, fn in TOOLS.items()
])

TOOL_NAMES = ", ".join(TOOLS.keys())


# ── ReAct prompt ──────────────────────────────────────────────────────────────

def build_system_prompt() -> str:
    return f"""You are a helpful store assistant. Answer questions using the tools below.

AVAILABLE TOOLS:
{TOOL_DESCRIPTIONS}

Use this EXACT format every time:

Thought: what do I need to do?
Action: tool_name_here
Action Input: input to the tool

After seeing the Observation, continue with another Thought/Action or:

Thought: I have enough information now.
Final Answer: your complete answer here

Available tool names: {TOOL_NAMES}
"""


def parse_llm_output(text: str) -> dict:
    """
    Read LLM output and extract:
      - action + action_input  (if LLM wants to call a tool)
      - final_answer           (if LLM is done)

    LLM output looks like:
      Thought: I need order count
      Action: run_sql
      Action Input: how many orders did Alice place?

    OR:
      Thought: I have everything
      Final Answer: Alice placed 7 orders...
    """
    # Check for Final Answer first
    final = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL | re.IGNORECASE)
    if final:
        return {"type": "final", "answer": final.group(1).strip()}

    # Check for Action + Action Input
    action       = re.search(r"Action:\s*(.+)",       text, re.IGNORECASE)
    action_input = re.search(r"Action Input:\s*(.+)", text, re.DOTALL | re.IGNORECASE)

    if action and action_input:
        return {
            "type":   "action",
            "tool":   action.group(1).strip(),
            "input":  action_input.group(1).strip(),
        }

    # LLM gave unexpected format
    return {"type": "unknown", "raw": text}


# ── Main ReAct loop ───────────────────────────────────────────────────────────

def run(question: str) -> str:
    """
    Run the ReAct loop:
      Build prompt → call LLM → parse → call tool → add observation → repeat
    """
    print(f"\n{'='*60}")
    print(f"AGENT START")
    print(f"Question: {question}")
    print(f"{'='*60}")

    system_prompt = build_system_prompt()

    # conversation_history holds the growing Thought/Action/Observation chain
    # Each iteration appends to this so LLM remembers previous steps
    conversation_history = f"Question: {question}\n"

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n── Iteration {iteration} ──────────────────────────────────")

        # ── Step 1: Call LLM ──────────────────────────────────────────────────
        # Send system prompt + full conversation history to LLM
        full_prompt = system_prompt + "\n" + conversation_history + "\nThought:"

        response = ollama.chat(
            model=GENERATE_MODEL,
            messages=[{"role": "user", "content": full_prompt}],
        )
        llm_output = "Thought:" + response["message"]["content"]
        print(f"LLM output:\n{llm_output}")

        # ── Step 2: Parse LLM output ──────────────────────────────────────────
        parsed = parse_llm_output(llm_output)

        # ── Step 3: Final Answer → stop loop ──────────────────────────────────
        if parsed["type"] == "final":
            print(f"\n✅ FINAL ANSWER: {parsed['answer']}")
            print(f"{'='*60}\n")
            return parsed["answer"]

        # ── Step 4: Call the tool ─────────────────────────────────────────────
        if parsed["type"] == "action":
            tool_name  = parsed["tool"]
            tool_input = parsed["input"]

            print(f"\n→ Calling tool: {tool_name}")
            print(f"→ With input:   {tool_input}")

            if tool_name not in TOOLS:
                observation = f"Error: tool '{tool_name}' not found. Available: {TOOL_NAMES}"
            else:
                try:
                    # This is where the actual Python function runs
                    tool_fn     = TOOLS[tool_name]
                    observation = tool_fn.invoke(tool_input)
                except Exception as e:
                    observation = f"Tool error: {e}"

            print(f"→ Observation:  {str(observation)[:150]}")

            # ── Step 5: Add to history, loop again ───────────────────────────
            # LLM will see this in the next iteration
            conversation_history += (
                f"\n{llm_output}"
                f"\nObservation: {observation}\n"
            )

        else:
            # LLM gave bad format — add a nudge and retry
            conversation_history += f"\n{llm_output}\nObservation: Please follow the exact format.\n"

    return "Agent reached max iterations without a final answer."
