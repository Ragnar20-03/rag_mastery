"""
main.py — CLI for GitHub Codebase RAG

Usage:
  python main.py index <folder>              Index a local folder
  python main.py ask   "<question>"          Ask a question
  python main.py ask   "<question>" --lang python --type function
  python main.py list                        Show all indexed files
  python main.py clear                       Wipe the index
"""

import sys
from indexer import index_directory, clone_and_index, list_files, clear_index
from retriever import retrieve_and_answer


def cmd_clone(args):
    if not args:
        print("Usage: python main.py clone <github_url>")
        return
    try:
        repo_name = clone_and_index(args[0])
        print(f"\n✅ '{repo_name}' cloned and indexed.")
    except Exception as e:
        print(f"Error: {e}")


def cmd_index(args):
    if not args:
        print("Usage: python main.py index <folder_path>")
        return
    folder = args[0]
    index_directory(folder)


def cmd_ask(args):
    if not args:
        print("Usage: python main.py ask \"<question>\" [--lang python] [--type function]")
        return

    question   = args[0]
    language   = None
    chunk_type = None

    i = 1
    while i < len(args):
        if args[i] == "--lang" and i + 1 < len(args):
            language = args[i + 1]; i += 2
        elif args[i] == "--type" and i + 1 < len(args):
            chunk_type = args[i + 1]; i += 2
        else:
            i += 1

    answer = retrieve_and_answer(question, language=language, chunk_type=chunk_type)
    print("\n" + "="*60)
    print("FINAL ANSWER")
    print("="*60)
    print(answer)


def cmd_list(_args):
    files = list_files()
    if not files:
        print("No files indexed yet.")
        return
    print(f"\n{'='*60}")
    print(f"INDEXED FILES ({len(files)} files)")
    print(f"{'='*60}")
    for f in files:
        print(f"  [{f['language']:12}] {f['chunks']:3} chunks  {f['file_path']}")
    print(f"{'='*60}\n")


def cmd_clear(_args):
    clear_index()
    print("Index cleared.")


COMMANDS = {
    "clone": cmd_clone,
    "index": cmd_index,
    "ask":   cmd_ask,
    "list":  cmd_list,
    "clear": cmd_clear,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Commands: clone | index | ask | list | clear")
        sys.exit(1)

    COMMANDS[sys.argv[1]](sys.argv[2:])
