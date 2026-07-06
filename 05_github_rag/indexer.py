"""
indexer.py — Embed code chunks and store in ChromaDB.

Each chunk from parser.py becomes:
  - One vector (768-dim via nomic-embed-text) stored in ChromaDB
  - Rich metadata: file_path, name, type, language, start_line, end_line

The chunk ID is deterministic (hash of file+name+line) so re-indexing
the same file is idempotent — it overwrites the existing entry.
"""

import os
import shutil
import tempfile
from pathlib import Path

import chromadb
import ollama

from parser import parse_directory, parse_file

VECTORSTORE_PATH = os.path.join(os.path.dirname(__file__), "vectorstore")
COLLECTION_NAME  = "codebase"
EMBED_MODEL      = "nomic-embed-text"


def get_collection():
    client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _embed(text: str) -> list[float]:
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def index_directory(folder: str):
    """
    Parse every file in a folder, embed each chunk, and store in ChromaDB.
    Detailed logs show each file, each chunk, and the embedding step.
    """
    chunks = parse_directory(folder)

    if not chunks:
        print("No chunks produced — check the folder path.")
        return

    collection = get_collection()

    print(f"\n{'='*60}")
    print(f"EMBEDDING & INDEXING  ({len(chunks)} chunks)")
    print(f"Model: {EMBED_MODEL}  |  DB: {VECTORSTORE_PATH}")
    print(f"{'='*60}")

    ids        = []
    embeddings = []
    documents  = []
    metadatas  = []

    skipped = 0
    for i, chunk in enumerate(chunks, 1):
        # Skip empty chunks — ollama returns empty vector for empty text
        if not chunk["text"].strip():
            print(f"\n  Chunk {i}/{len(chunks)}: SKIPPED (empty text)")
            skipped += 1
            continue

        print(f"\n  Chunk {i}/{len(chunks)}: [{chunk['type']}] {chunk['name']}")
        print(f"    File      : {chunk['file_path']}")
        print(f"    Lines     : {chunk['start_line']}–{chunk['end_line']}")
        print(f"    Chars     : {len(chunk['text'])}")
        preview = chunk["text"][:80].replace("\n", "↵ ")
        print(f"    Preview   : {preview}...")
        print(f"    Embedding : calling nomic-embed-text ...", end=" ", flush=True)

        vec = _embed(chunk["text"])

        # Skip if embedding came back empty
        if not vec:
            print(f"✗  empty vector — skipping")
            skipped += 1
            continue

        print(f"✓  [{len(vec)}-dim vector]")

        ids.append(chunk["id"])
        embeddings.append(vec)
        documents.append(chunk["text"])
        metadatas.append({
            "name":       chunk["name"],
            "type":       chunk["type"],
            "language":   chunk["language"],
            "file_path":  chunk["file_path"],
            "start_line": chunk["start_line"],
            "end_line":   chunk["end_line"],
        })

    # Upsert in one batch
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    print(f"\n{'='*60}")
    print(f"INDEXING COMPLETE — {len(ids)} chunks stored, {skipped} skipped (empty)")
    print(f"{'='*60}\n")


def clone_and_index(github_url: str) -> str:
    """
    Clone a GitHub repo to a temp folder, index it, then delete the clone.
    Returns the repo name so the UI can display it.

    Flow:
      git clone <url> /tmp/xxxx/   ← gitpython does this
           ↓
      parse_directory(tmp_folder)  ← same as local indexing
           ↓
      embed + store in ChromaDB
           ↓
      shutil.rmtree(tmp_folder)    ← clean up, we don't need the files anymore
    """
    import git  # gitpython

    # Detect subfolder URLs like /tree/main/folder — not cloneable
    if "/tree/" in github_url:
        raise RuntimeError(
            "That is a subfolder URL, not a repo URL.\n"
            f"Use the root repo URL instead: "
            f"https://github.com/{github_url.split('github.com/')[1].split('/tree/')[0]}"
        )

    # Derive a readable repo name from the URL
    repo_name = github_url.rstrip("/").split("/")[-1].replace(".git", "")

    tmp_dir = tempfile.mkdtemp(prefix=f"rag_{repo_name}_")

    print(f"\n{'='*60}")
    print(f"CLONING GITHUB REPO")
    print(f"  URL  : {github_url}")
    print(f"  Into : {tmp_dir}")
    print(f"{'='*60}")

    try:
        git.Repo.clone_from(github_url, tmp_dir)
        print(f"  Clone complete.")
    except Exception as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"Git clone failed: {e}")

    try:
        index_directory(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"  Temp folder deleted.")

    return repo_name


def list_files() -> list[dict]:
    """Return one entry per unique file indexed."""
    col = get_collection()
    if col.count() == 0:
        return []

    result    = col.get()
    seen      = {}
    for meta in result["metadatas"]:
        fp = meta["file_path"]
        if fp not in seen:
            seen[fp] = {"file_path": fp, "language": meta["language"], "chunks": 0}
        seen[fp]["chunks"] += 1

    return list(seen.values())


def clear_index():
    """Wipe the entire vector store."""
    client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
    client.delete_collection(COLLECTION_NAME)
    print("Index cleared.")
