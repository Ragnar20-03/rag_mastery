"""
main.py — CLI for Agentic RAG

Commands:
  python main.py setup        Create DB + index docs
  python main.py ask "<q>"    Ask the agent a question
"""

import sys
from database import setup
from tools import index_docs
from agent import run


def cmd_setup(_args):
    print("Setting up database...")
    setup()
    print("\nIndexing policy documents...")
    index_docs()
    print("\n✅ Ready. Run: python main.py ask \"your question\"")


def cmd_ask(args):
    if not args:
        print("Usage: python main.py ask \"<question>\"")
        return
    answer = run(args[0])
    print(f"\n{'='*60}")
    print("FINAL ANSWER")
    print("="*60)
    print(answer)


COMMANDS = {"setup": cmd_setup, "ask": cmd_ask}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Commands: setup | ask")
        sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])
