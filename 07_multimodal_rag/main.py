"""
main.py — CLI for Multimodal RAG

Usage:
  python main.py index <file_or_folder>
  python main.py ask "<question>"
  python main.py list
  python main.py clear
"""

import os
import sys
from indexer import index_file, list_docs, clear_index
from retriever import answer


def cmd_index(args):
    if not args:
        print("Usage: python main.py index <file_or_folder>")
        return
    path = args[0]
    if os.path.isdir(path):
        for fname in sorted(os.listdir(path)):
            fpath = os.path.join(path, fname)
            if os.path.isfile(fpath):
                index_file(fpath)
    else:
        index_file(path)


def cmd_ask(args):
    if not args:
        print("Usage: python main.py ask \"<question>\"")
        return
    result = answer(args[0])
    print("\n" + "="*60)
    print("ANSWER")
    print("="*60)
    print(result["answer"])


def cmd_list(_args):
    docs = list_docs()
    if not docs:
        print("Nothing indexed.")
        return
    for d in docs:
        print(f"  [{d['type']:20}] {d['chunks']:3} chunks  {d['source']}")


def cmd_clear(_args):
    clear_index()


COMMANDS = {"index": cmd_index, "ask": cmd_ask, "list": cmd_list, "clear": cmd_clear}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Commands: index | ask | list | clear")
        sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])
