"""
processor.py — Extract text from any file type.

Strategy:
  .pdf  → pdfplumber (reads text layer directly, no AI needed)
  .png/.jpg/.jpeg/.bmp/.tiff → moondream via Ollama (vision model describes the image)
  .txt/.md  → read directly

For images, moondream reads the image and returns a text description.
That description is then chunked + embedded like any other text.
"""

import base64
import os
from pathlib import Path

import pdfplumber
import ollama

VISION_MODEL = "moondream"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
PDF_EXTS   = {".pdf"}
TEXT_EXTS  = {".txt", ".md", ".rst"}


def _image_to_base64(file_path: str) -> str:
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _describe_image(file_path: str) -> str:
    """
    Send image to moondream (vision LLM via Ollama).
    Model looks at the image and returns a detailed text description.
    This description is what gets embedded and stored.
    """
    print(f"    Sending to {VISION_MODEL} vision model ...", end=" ", flush=True)

    image_b64 = _image_to_base64(file_path)

    response = ollama.chat(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": (
                "Describe this image in full detail. "
                "If it contains text, extract all the text exactly. "
                "If it contains a chart or table, describe the data shown. "
                "If it contains a diagram, explain what it represents."
            ),
            "images": [image_b64],
        }],
    )

    description = response["message"]["content"]
    print(f"✓  ({len(description)} chars)")
    return description


def _extract_pdf(file_path: str) -> list[dict]:
    """
    Extract text page by page from a PDF using pdfplumber.
    Each page becomes one document entry.
    """
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            text = text.strip()

            if not text:
                print(f"    Page {i}: no text layer — skipping")
                continue

            print(f"    Page {i}: {len(text)} chars extracted")
            pages.append({
                "text":     text,
                "source":   os.path.basename(file_path),
                "page":     i,
                "type":     "pdf_page",
            })

    return pages


def process_file(file_path: str) -> list[dict]:
    """
    Process any supported file → return list of {text, source, type, ...} dicts.
    These dicts are then chunked + embedded by indexer.py.
    """
    ext  = Path(file_path).suffix.lower()
    name = os.path.basename(file_path)

    print(f"\n  Processing: {name}  [{ext}]")

    if ext in PDF_EXTS:
        print(f"  Strategy: pdfplumber (text layer extraction)")
        return _extract_pdf(file_path)

    if ext in IMAGE_EXTS:
        print(f"  Strategy: moondream vision model (image understanding)")
        description = _describe_image(file_path)
        return [{
            "text":   description,
            "source": name,
            "page":   1,
            "type":   "image_description",
        }]

    if ext in TEXT_EXTS:
        print(f"  Strategy: direct text read")
        text = Path(file_path).read_text(encoding="utf-8", errors="ignore").strip()
        return [{"text": text, "source": name, "page": 1, "type": "text"}]

    print(f"  Skipped: unsupported extension {ext}")
    return []
