"""
main.py — CLI for Knowledge Graph RAG

Commands:
  python main.py index <file_or_folder>
  python main.py ask "<question>"
  python main.py graph              Show graph stats
  python main.py list               Show indexed docs
  python main.py clear
"""

import os
import sys
from indexer import index_file, list_docs, clear_all
from retriever import ask
from graph_store import load_graph, get_stats


def cmd_index(args):
    if not args:
        print("Usage: python main.py index <path>")
        return
    path = args[0]
    if os.path.isdir(path):
        for fname in sorted(os.listdir(path)):
            fpath = os.path.join(path, fname)
            if os.path.isfile(fpath) and fname.endswith(".txt"):
                index_file(fpath)
    else:
        index_file(path)


def cmd_ask(args):
    if not args:
        print("Usage: python main.py ask \"<question>\"")
        return
    result = ask(args[0])
    print("\n" + "="*60)
    print("ANSWER")
    print("="*60)
    print(result["answer"])


def cmd_graph(_args):
    G     = load_graph()
    stats = get_stats(G)
    print(f"\n── KNOWLEDGE GRAPH ─────────────────────────")
    print(f"  Nodes (entities)     : {stats['nodes']}")
    print(f"  Edges (relationships): {stats['edges']}")
    print(f"\n  All entities:")
    for node, data in G.nodes(data=True):
        print(f"    [{data.get('type','?'):12}] {node}")
    print(f"\n  All relationships:")
    for u, v, data in G.edges(data=True):
        print(f"    {u} --[{data.get('relationship','?')}]--> {v}")


def cmd_list(_args):
    docs = list_docs()
    if not docs:
        print("Nothing indexed.")
    for d in docs:
        print(f"  {d}")


def cmd_clear(_args):
    clear_all()


COMMANDS = {
    "index": cmd_index,
    "ask":   cmd_ask,
    "graph": cmd_graph,
    "list":  cmd_list,
    "clear": cmd_clear,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Commands: index | ask | graph | list | clear")
        sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])
