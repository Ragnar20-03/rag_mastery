"""
parser.py — Code-aware file parser.

Strategy:
  .py files   → Python built-in `ast` module (100% reliable)
  other code  → line-based chunking (JS, TS, Java, Go, etc.)
  text/config → line-based chunking (MD, TXT, YAML, JSON)

For Python files specifically, the ast module lets us extract:
  - Top-level functions           → one chunk each
  - Classes (with full body)      → one chunk
  - Methods inside classes        → one chunk each (for precise retrieval)

This means "Where is JWT verified?" finds exactly `verify_token` in auth.py,
not half of a split character window.
"""

import ast
import hashlib
import os
from pathlib import Path

# Extensions to process
PYTHON_EXTS   = {".py"}
CODE_EXTS     = {".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs",
                 ".c", ".cpp", ".h", ".rb", ".cs", ".php", ".swift", ".kt"}
TEXT_EXTS     = {".md", ".txt", ".rst", ".yaml", ".yml", ".json",
                 ".toml", ".cfg", ".ini", ".html", ".htm"}

# Skip these — they clutter the index
SKIP_DIRS     = {".git", "__pycache__", ".venv", "venv", "env",
                 "node_modules", ".eggs", "dist", "build", ".mypy_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".dylib", ".dll", ".class",
                 ".jar", ".png", ".jpg", ".jpeg", ".gif", ".ico",
                 ".zip", ".tar", ".gz", ".lock"}


def _chunk_id(file_path: str, name: str, start_line: int) -> str:
    """Stable, short chunk ID from file + name + line."""
    raw = f"{file_path}::{name}::{start_line}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


# ── Python AST parsing ────────────────────────────────────────────────────────

def _parse_python(file_path: str) -> list[dict]:
    """
    Use Python's built-in ast module to extract functions, classes, methods.

    ast.parse() reads the source and builds a tree. We walk the top level
    of the tree to find FunctionDef and ClassDef nodes. For each ClassDef
    we also walk one level deeper to get its methods.
    """
    try:
        source = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    lines = source.splitlines()

    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Can't parse → treat entire file as one chunk
        return [{
            "id":         _chunk_id(file_path, Path(file_path).stem, 1),
            "text":       source,
            "name":       Path(file_path).stem,
            "type":       "module",
            "language":   "python",
            "file_path":  file_path,
            "start_line": 1,
            "end_line":   len(lines),
        }]

    chunks = []

    for node in ast.iter_child_nodes(tree):

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            text = "\n".join(lines[node.lineno - 1 : node.end_lineno]).strip()
            if not text:
                continue
            chunks.append({
                "id":         _chunk_id(file_path, node.name, node.lineno),
                "text":       text,
                "name":       node.name,
                "type":       "function",
                "language":   "python",
                "file_path":  file_path,
                "start_line": node.lineno,
                "end_line":   node.end_lineno,
            })

        elif isinstance(node, ast.ClassDef):
            # Full class as one chunk
            class_text = "\n".join(lines[node.lineno - 1 : node.end_lineno]).strip()
            if not class_text:
                continue
            chunks.append({
                "id":         _chunk_id(file_path, node.name, node.lineno),
                "text":       class_text,
                "name":       node.name,
                "type":       "class",
                "language":   "python",
                "file_path":  file_path,
                "start_line": node.lineno,
                "end_line":   node.end_lineno,
            })

            # Each method as its own chunk too
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_name = f"{node.name}.{child.name}"
                    method_text = "\n".join(lines[child.lineno - 1 : child.end_lineno]).strip()
                    if not method_text:
                        continue
                    chunks.append({
                        "id":         _chunk_id(file_path, method_name, child.lineno),
                        "text":       method_text,
                        "name":       method_name,
                        "type":       "method",
                        "language":   "python",
                        "file_path":  file_path,
                        "start_line": child.lineno,
                        "end_line":   child.end_lineno,
                    })

    if not chunks:
        # File has no top-level functions or classes (e.g. only constants)
        chunks.append({
            "id":         _chunk_id(file_path, Path(file_path).stem, 1),
            "text":       source,
            "name":       Path(file_path).stem,
            "type":       "module",
            "language":   "python",
            "file_path":  file_path,
            "start_line": 1,
            "end_line":   len(lines),
        })

    return chunks


# ── Generic line-based chunking (JS, Go, config, text, etc.) ─────────────────

def _parse_generic(file_path: str, language: str, chunk_lines: int = 60) -> list[dict]:
    """
    Split a file into overlapping windows of lines.
    chunk_lines = 60 lines per chunk, 15-line overlap.
    """
    try:
        source = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    lines = source.splitlines()
    if not lines:
        return []

    overlap  = chunk_lines // 4
    step     = chunk_lines - overlap
    chunks   = []
    idx      = 0

    for start in range(0, len(lines), step):
        end       = min(start + chunk_lines, len(lines))
        text      = "\n".join(lines[start:end]).strip()
        if not text:
            continue
        name = f"{Path(file_path).stem}_chunk_{idx}"
        chunks.append({
            "id":         _chunk_id(file_path, name, start + 1),
            "text":       text,
            "name":       name,
            "type":       "snippet",
            "language":   language,
            "file_path":  file_path,
            "start_line": start + 1,
            "end_line":   end,
        })
        idx += 1
        if end == len(lines):
            break

    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

def parse_file(file_path: str) -> list[dict]:
    """Parse a single file and return its chunks."""
    ext = Path(file_path).suffix.lower()

    if ext in PYTHON_EXTS:
        return _parse_python(file_path)

    if ext in CODE_EXTS:
        lang_map = {
            ".js": "javascript", ".jsx": "javascript",
            ".ts": "typescript", ".tsx": "typescript",
            ".java": "java", ".go": "go", ".rs": "rust",
            ".c": "c", ".cpp": "cpp", ".h": "c",
            ".rb": "ruby", ".cs": "csharp",
            ".php": "php", ".swift": "swift", ".kt": "kotlin",
        }
        return _parse_generic(file_path, lang_map.get(ext, "code"))

    if ext in TEXT_EXTS:
        return _parse_generic(file_path, "text", chunk_lines=40)

    return []  # binary / unrecognised — skip


def parse_directory(folder: str) -> list[dict]:
    """
    Walk a directory tree and parse every supported file.
    Returns a flat list of all chunks across all files.
    Logs progress to terminal.
    """
    folder   = os.path.abspath(folder)
    all_chunks = []
    file_count = 0
    skip_count = 0

    print(f"\n{'='*60}")
    print(f"PARSING DIRECTORY: {folder}")
    print(f"{'='*60}")

    for root, dirs, files in os.walk(folder):
        # Prune skip dirs in-place so os.walk won't descend into them
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for fname in sorted(files):
            ext = Path(fname).suffix.lower()

            if ext in SKIP_SUFFIXES:
                skip_count += 1
                continue

            full_path = os.path.join(root, fname)
            chunks    = parse_file(full_path)

            if not chunks:
                skip_count += 1
                continue

            file_count += 1
            print(f"\n  FILE [{file_count}]: {os.path.relpath(full_path, folder)}")
            print(f"  Extension : {ext}")
            print(f"  Strategy  : {'AST (ast module)' if ext == '.py' else 'line-based'}")
            print(f"  Chunks    : {len(chunks)}")

            for c in chunks:
                print(f"    ├─ [{c['type']:8}] {c['name']:40} lines {c['start_line']}–{c['end_line']}")

            all_chunks.extend(chunks)

    print(f"\n{'='*60}")
    print(f"PARSE COMPLETE")
    print(f"  Files processed : {file_count}")
    print(f"  Files skipped   : {skip_count}")
    print(f"  Total chunks    : {len(all_chunks)}")
    print(f"{'='*60}\n")

    return all_chunks
