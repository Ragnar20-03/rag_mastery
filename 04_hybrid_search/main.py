"""
main.py — CLI for Hybrid Search RAG

Commands:
  index <file or folder>     Index documents into ChromaDB + BM25
  list                       Show all indexed documents
  ask  <question>            Hybrid search → answer
  clear                      Wipe both indexes

Usage:
  python main.py index ./docs/
  python main.py list
  python main.py ask "What does Section 4.2(b) say?"
  python main.py ask "What are the termination conditions?" --top-k 8
  python main.py clear
"""

import sys
import os
import argparse

from loaders import load, SUPPORTED
from indexer import index_document, list_documents, clear_index
from retriever import ask


def cmd_index(args):
    path = args.path
    if os.path.isfile(path):
        doc = load(path)
        if doc:
            doc_id = index_document(doc)
            print(f"\nDone. doc_id: {doc_id}")
        else:
            print("Could not load file.")
            sys.exit(1)

    elif os.path.isdir(path):
        files = [
            os.path.join(path, f)
            for f in os.listdir(path)
            if os.path.splitext(f)[1].lower() in SUPPORTED
        ]
        if not files:
            print(f"No supported files found in {path}")
            sys.exit(1)
        print(f"Found {len(files)} file(s) in {path}")
        for fpath in sorted(files):
            doc = load(fpath)
            if doc:
                index_document(doc)
        print(f"\nAll done. Run: python main.py list")
    else:
        print(f"Path not found: {path}")
        sys.exit(1)


def cmd_list(args):
    docs = list_documents()
    if not docs:
        print("Index is empty.")
        return
    print(f"\nIndexed documents ({len(docs)} total):\n")
    for d in docs:
        print(f"  [{d['file_type'].upper():>5}]  {d['filename']}  ({d['chunk_count']} chunks)")
        print(f"           doc_id: {d['doc_id']}")


def cmd_ask(args):
    print(f"\nQuestion : {args.question}")
    print("=" * 60)
    try:
        result = ask(args.question, top_k=args.top_k)
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print("ANSWER")
    print("=" * 60)
    print(result["answer"])
    print("\n--- Sources (reranked) ---")
    for s in result["sources"]:
        print(f"  [{s['rerank_score']:>7.4f}]  {s['filename']}  ({s['file_type']})")


def cmd_clear(args):
    clear_index()


def main():
    parser = argparse.ArgumentParser(description="Hybrid Search RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index a file or folder")
    p_index.add_argument("path")

    sub.add_parser("list", help="List indexed documents")

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=5)

    sub.add_parser("clear", help="Wipe both indexes")

    args = parser.parse_args()
    {"index": cmd_index, "list": cmd_list, "ask": cmd_ask, "clear": cmd_clear}[args.command](args)


if __name__ == "__main__":
    main()
