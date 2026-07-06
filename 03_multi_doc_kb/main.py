"""
main.py — CLI for Multi-Document Knowledge Base

Commands:
  index  <file>          Index a single file
  index  <folder>        Index all supported files in a folder
  list                   Show all indexed documents
  delete <doc_id>        Remove one document from the index
  ask    <question>      Query all indexed documents
  ask    <question> --type pdf   Query only PDFs
  clear                  Wipe the entire index

Usage:
  python main.py index ./docs/handbook.pdf
  python main.py index ./docs/
  python main.py list
  python main.py ask "What is the refund policy?"
  python main.py ask "Show Python examples" --type md
  python main.py delete abc123
  python main.py clear
"""

import sys
import os
import argparse

from loaders import load, SUPPORTED
from indexer import index_document, list_documents, delete_document, clear_index
from retriever import ask


def cmd_index(args):
    path = args.path

    if os.path.isfile(path):
        # Single file
        doc = load(path)
        if doc:
            doc_id = index_document(doc)
            print(f"\nDone. doc_id: {doc_id}")
        else:
            print("Could not load file.")
            sys.exit(1)

    elif os.path.isdir(path):
        # Folder — index all supported files
        files = [
            os.path.join(path, f)
            for f in os.listdir(path)
            if os.path.splitext(f)[1].lower() in SUPPORTED
        ]
        if not files:
            print(f"No supported files found in {path}")
            sys.exit(1)

        print(f"Found {len(files)} supported file(s) in {path}")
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
        print("Index is empty. Add documents with: python main.py index <file>")
        return
    print(f"\nIndexed documents ({len(docs)} total):\n")
    for doc in docs:
        print(f"  [{doc['file_type'].upper():>5}]  {doc['filename']}")
        print(f"          chunks: {doc['chunk_count']}   doc_id: {doc['doc_id']}")


def cmd_delete(args):
    delete_document(args.doc_id)
    print("Deleted. Run: python main.py list")


def cmd_ask(args):
    print(f"\nQuestion : {args.question}")
    if args.type:
        print(f"Filter   : file_type = {args.type}")
    print("=" * 60)

    try:
        result = ask(args.question, top_k=args.top_k, file_type=args.type or None)
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print("ANSWER")
    print("=" * 60)
    print(result["answer"])

    print("\n--- Sources ---")
    for s in result["sources"]:
        print(f"  [{s['score']:.2f}]  {s['filename']}  ({s['file_type']})")


def cmd_clear(args):
    clear_index()


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Document Knowledge Base RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # index
    p_index = sub.add_parser("index", help="Index a file or folder")
    p_index.add_argument("path", help="Path to a file or directory")

    # list
    sub.add_parser("list", help="List all indexed documents")

    # delete
    p_del = sub.add_parser("delete", help="Remove a document from the index")
    p_del.add_argument("doc_id", help="doc_id shown in 'list' output")

    # ask
    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question", help="Your question (in quotes)")
    p_ask.add_argument("--type", help="Filter by file type: pdf, docx, md, txt, pptx, html")
    p_ask.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve (default 5)")

    # clear
    sub.add_parser("clear", help="Wipe the entire index")

    args = parser.parse_args()
    {"index": cmd_index, "list": cmd_list, "delete": cmd_delete,
     "ask": cmd_ask, "clear": cmd_clear}[args.command](args)


if __name__ == "__main__":
    main()
