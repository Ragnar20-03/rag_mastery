"""
main.py — CLI Entry Point

Wires together scraper → indexer → retriever into a clean command-line interface.

Commands:
  index  — scrape a URL (or crawl a site) and index it
  ask    — query the indexed content
  clear  — wipe the index

Usage examples:
  python main.py index https://example.com
  python main.py index https://docs.python.org/3/tutorial/ --crawl --max-pages 15
  python main.py ask "What is a decorator?"
  python main.py clear
"""

import sys
import argparse

from scraper import scrape, crawl
from indexer import index_pages, clear_index
from retriever import ask


def cmd_index(args):
    """
    Scrape one URL or crawl an entire site, then index into ChromaDB.

    --crawl flag: activates the BFS crawler instead of single-page scrape.
    --max-pages:  caps how many pages the crawler visits (default 20).
    """
    if args.crawl:
        # Multi-page mode: BFS crawler follows links from the root URL
        pages = crawl(args.url, max_pages=args.max_pages)
    else:
        # Single-page mode: scrape exactly one URL
        print(f"Scraping: {args.url}")
        page = scrape(args.url)
        if not page:
            print("Failed to scrape the URL. Check that it's accessible.")
            sys.exit(1)
        pages = [page]
        print(f"  Got {len(page['text'])} chars from '{page['title']}'")

    index_pages(pages)
    print("\nReady! Run: python main.py ask \"your question here\"")


def cmd_ask(args):
    """
    Query the indexed content and print the answer with source citations.

    The relevance score (0.0 → 1.0) next to each source tells you how
    semantically similar that chunk was to the question.
    High score (>0.7): very relevant.
    Low score (<0.4): the retriever is reaching — answer may be less reliable.
    """
    print(f"\nQuestion: {args.question}")
    print("=" * 60)

    try:
        result = ask(args.question)
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(result["answer"])

    print("\n--- Sources ---")
    for s in result["sources"]:
        title = s["title"] if s["title"] else s["url"]
        print(f"  [{s['score']:.2f}] {title}")
        print(f"        {s['url']}")

    # Optional: show raw chunks for debugging
    if args.verbose:
        print("\n--- Retrieved Chunks (debug) ---")
        for i, chunk in enumerate(result["chunks"], 1):
            print(f"\n[Chunk {i}] score={chunk['score']}  {chunk['url']}")
            print(chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""))


def cmd_clear(args):
    """Wipe the ChromaDB collection. Useful when re-indexing a changed site."""
    clear_index()


def main():
    parser = argparse.ArgumentParser(
        description="Website RAG — scrape, index, and query websites",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ── index subcommand ──────────────────────────────────────────────────────
    p_index = sub.add_parser("index", help="Scrape and index a URL")
    p_index.add_argument("url", help="URL to scrape/crawl")
    p_index.add_argument(
        "--crawl",
        action="store_true",
        help="Follow links on the same domain (crawl mode)",
    )
    p_index.add_argument(
        "--max-pages",
        type=int,
        default=20,
        help="Max pages to crawl in crawl mode (default: 20)",
    )

    # ── ask subcommand ────────────────────────────────────────────────────────
    p_ask = sub.add_parser("ask", help="Ask a question about the indexed content")
    p_ask.add_argument("question", help="Your question (wrap in quotes)")
    p_ask.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show the raw retrieved chunks (for debugging)",
    )

    # ── clear subcommand ──────────────────────────────────────────────────────
    sub.add_parser("clear", help="Delete the vector index and start fresh")

    args = parser.parse_args()

    commands = {
        "index": cmd_index,
        "ask":   cmd_ask,
        "clear": cmd_clear,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
