"""
loaders.py — One loader per file format

Job: take a file path → return clean text + metadata dict.
Every format stores text differently, so each needs its own parser.

Supported: .pdf, .docx, .pptx, .md, .txt, .html / .htm
"""

import os
import fitz                          # PyMuPDF — PDF parsing
import docx                          # python-docx — DOCX parsing
from pptx import Presentation        # python-pptx — PPTX parsing
from bs4 import BeautifulSoup        # HTML cleaning (same as Project 2)


SUPPORTED = {".pdf", ".docx", ".pptx", ".md", ".txt", ".html", ".htm"}


# ── Per-format loaders ────────────────────────────────────────────────────────

def load_pdf(path: str) -> str:
    """
    PDF → text, page by page.
    PyMuPDF (fitz) opens the binary PDF and extracts text from each page.
    We join pages with double newlines so the chunker can split on paragraph
    boundaries that naturally occur between pages.
    """
    doc = fitz.open(path)
    pages = []
    for page_num, page in enumerate(doc, 1):
        text = page.get_text()
        if text.strip():
            pages.append(text)
        print(f"    page {page_num}/{len(doc)} — {len(text):,} chars")
    return "\n\n".join(pages)


def load_docx(path: str) -> str:
    """
    DOCX → text, paragraph by paragraph.
    A .docx file is actually a ZIP containing XML. python-docx reads that XML
    and gives us a list of Paragraph objects. Each paragraph is one logical
    block of text (like a heading or a body paragraph).
    """
    document = docx.Document(path)
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    print(f"    {len(paragraphs)} paragraphs extracted")
    return "\n\n".join(paragraphs)


def load_pptx(path: str) -> str:
    """
    PPTX → text, slide by slide, shape by shape.
    PowerPoint files have slides, each slide has shapes (text boxes, titles).
    We label each slide so the LLM knows context ("Slide 3" might be the budget).
    """
    prs = Presentation(path)
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        texts.append(text)
        if texts:
            slide_text = f"[Slide {i}]\n" + "\n".join(texts)
            slides.append(slide_text)
            print(f"    slide {i}/{len(prs.slides)} — {len(slide_text):,} chars")
    return "\n\n".join(slides)


def load_md(path: str) -> str:
    """
    Markdown → raw text (keep the # and ** symbols).
    We keep markdown syntax because the LLM understands it — headings and
    bold text give structural context. No extra parsing needed.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"    {len(text):,} chars read")
    return text


def load_txt(path: str) -> str:
    """Plain text — just read it."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"    {len(text):,} chars read")
    return text


def load_html(path: str) -> str:
    """
    Local HTML file → clean text (same strategy as Project 2 scraper).
    Strip nav/footer/scripts, extract body text.
    """
    with open(path, "r", encoding="utf-8") as f:
        html = f.read()
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    clean = "\n".join(lines)
    print(f"    {len(clean):,} chars after HTML cleaning")
    return clean


# ── Dispatcher ────────────────────────────────────────────────────────────────

_LOADERS = {
    ".pdf":  load_pdf,
    ".docx": load_docx,
    ".pptx": load_pptx,
    ".md":   load_md,
    ".txt":  load_txt,
    ".html": load_html,
    ".htm":  load_html,
}


def load(path: str, display_name: str = None) -> dict | None:
    """
    Auto-detect file type from extension, run the right loader.

    Returns:
      { filename, file_type, text }   — ready to be chunked
      None                            — if unsupported or too little content
    """
    ext = os.path.splitext(path)[1].lower()
    filename = display_name or os.path.basename(path)

    if ext not in _LOADERS:
        print(f"[skip] Unsupported format: {ext}  (supported: {', '.join(SUPPORTED)})")
        return None

    print(f"\n[Loading] {filename}  ({ext})")
    text = _LOADERS[ext](path)

    if len(text.strip()) < 50:
        print(f"[skip] {filename} — too little content to index")
        return None

    print(f"  Total extracted: {len(text):,} characters")

    return {
        "filename":  filename,
        "file_type": ext.lstrip("."),
        "text":      text,
    }
