"""
loaders.py — File loaders for TXT, MD, PDF

Same job as Project 3: take a file path, return clean {filename, file_type, text}.
Project 4's focus is retrieval (hybrid search), not loading — so we keep this simple.
"""

import os
import fitz
from bs4 import BeautifulSoup

SUPPORTED = {".txt", ".md", ".pdf", ".html", ".htm"}

_LOADERS = {}


def load_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(path: str) -> str:
    doc = fitz.open(path)
    pages = [page.get_text() for page in doc if page.get_text().strip()]
    return "\n\n".join(pages)


def load_html(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        html = f.read()
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    lines = [l.strip() for l in soup.get_text(separator="\n").splitlines() if l.strip()]
    return "\n".join(lines)


_LOADERS = {
    ".txt":  load_txt,
    ".md":   load_txt,   # markdown is plain text
    ".pdf":  load_pdf,
    ".html": load_html,
    ".htm":  load_html,
}


def load(path: str, display_name: str = None) -> dict | None:
    ext = os.path.splitext(path)[1].lower()
    filename = display_name or os.path.basename(path)

    if ext not in _LOADERS:
        print(f"[skip] Unsupported: {ext}")
        return None

    print(f"\n[Loading] {filename}  ({ext})")
    text = _LOADERS[ext](path)

    if len(text.strip()) < 50:
        print(f"[skip] Too little content in {filename}")
        return None

    print(f"  Extracted {len(text):,} characters")
    return {"filename": filename, "file_type": ext.lstrip("."), "text": text}
