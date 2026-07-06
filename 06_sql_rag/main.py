"""
main.py — CLI for SQL + RAG

Usage:
  python main.py setup          Create + seed the database, index docs
  python main.py ask "<q>"      Ask a question
  python main.py schema         Print the database schema
  python main.py sql "<query>"  Run a raw SQL query directly
"""

import sys
from database import setup_database, get_schema, get_connection
from rag import index_docs
from retriever import ask


def cmd_setup(_args):
    print("Setting up database...")
    setup_database()
    print("\nIndexing policy documents...")
    index_docs()
    print("\nReady. Run: python main.py ask \"your question\"")


def cmd_ask(args):
    if not args:
        print("Usage: python main.py ask \"<question>\"")
        return
    result = ask(args[0])
    print("\n" + "="*60)
    print("ANSWER")
    print("="*60)
    print(result["answer"])


def cmd_schema(_args):
    conn   = get_connection()
    schema = get_schema(conn)
    conn.close()
    print("\n── DATABASE SCHEMA ─────────────────────────────")
    print(schema)


def cmd_sql(args):
    if not args:
        print("Usage: python main.py sql \"SELECT ...\"")
        return
    from sql_agent import run_query, format_result
    columns, rows = run_query(args[0])
    print(format_result(columns, rows))


COMMANDS = {
    "setup":  cmd_setup,
    "ask":    cmd_ask,
    "schema": cmd_schema,
    "sql":    cmd_sql,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Commands: setup | ask | schema | sql")
        sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])
