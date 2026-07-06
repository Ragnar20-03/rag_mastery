"""
sql_agent.py — Text-to-SQL pipeline.

Flow:
  1. get_schema()     — extract table/column info from live DB
  2. generate_sql()   — LLM reads schema + question → writes SQL
  3. run_query()      — execute SQL on real DB → get rows
  4. format_result()  — turn rows into readable string for LLM
"""

import sqlite3
import ollama

from database import get_connection, get_schema

GENERATE_MODEL = "llama3.2"


def generate_sql(question: str, schema: str) -> str:
    """
    Send schema + question to LLM.
    LLM returns a raw SQL SELECT string.
    """
    prompt = f"""You are an expert SQLite SQL writer.
Given the database schema below, write a single SQL query to answer the question.

SCHEMA:
{schema}

Rules:
- Write ONLY the raw SQL query — no explanation, no markdown, no backticks
- Only use SELECT statements (no INSERT, UPDATE, DELETE, DROP)
- Use proper SQLite syntax
- If the question involves dates, use SQLite date functions

Question: {question}

SQL:"""

    print(f"\n{'='*60}")
    print(f"TEXT-TO-SQL")
    print(f"  Question : {question}")
    print(f"  Sending schema + question to {GENERATE_MODEL} ...")

    response = ollama.chat(
        model=GENERATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    # Strip any accidental markdown backticks the LLM adds
    sql = response["message"]["content"].strip()
    sql = sql.replace("```sql", "").replace("```", "").strip()

    print(f"  Generated SQL : {sql}")
    return sql


def run_query(sql: str) -> tuple[list[str], list[tuple]]:
    """
    Execute the SQL on the real database.
    Returns (column_names, rows).
    Raises ValueError if query is not a SELECT.
    """
    if not sql.strip().upper().startswith("SELECT"):
        raise ValueError("Safety block: only SELECT queries are allowed.")

    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows    = cursor.fetchall()
        rows    = [tuple(row) for row in rows]

        print(f"  Query result  : {len(rows)} rows, columns: {columns}")
        for row in rows[:5]:   # show first 5 in terminal
            print(f"    {dict(zip(columns, row))}")
        if len(rows) > 5:
            print(f"    ... ({len(rows) - 5} more rows)")

        return columns, rows

    except sqlite3.Error as e:
        raise RuntimeError(f"SQL execution failed: {e}\nQuery: {sql}")
    finally:
        conn.close()


def format_result(columns: list[str], rows: list[tuple]) -> str:
    """Turn raw SQL result into a readable string for the LLM context."""
    if not rows:
        return "The query returned no results."

    if len(rows) == 1 and len(columns) == 1:
        # Single value result e.g. COUNT(*) = 142
        return f"{columns[0]}: {rows[0][0]}"

    lines = [" | ".join(columns)]
    lines.append("-" * len(lines[0]))
    for row in rows[:20]:   # cap at 20 rows sent to LLM
        lines.append(" | ".join(str(v) for v in row))

    if len(rows) > 20:
        lines.append(f"... ({len(rows) - 20} more rows not shown)")

    return "\n".join(lines)


def answer_with_sql(question: str) -> dict:
    """
    Full SQL pipeline:
      question → generate SQL → run → format → return result dict

    Returns:
      { "sql": str, "columns": list, "rows": list, "formatted": str }
    """
    conn   = get_connection()
    schema = get_schema(conn)
    conn.close()

    sql               = generate_sql(question, schema)
    columns, rows     = run_query(sql)
    formatted         = format_result(columns, rows)

    print(f"\n  Formatted result:\n{formatted}")
    print(f"{'='*60}")

    return {
        "sql":       sql,
        "columns":   columns,
        "rows":      rows,
        "formatted": formatted,
    }
