"""Turns uploaded file bytes into plain text.

Text and Markdown files are decoded as UTF-8. PDFs are read page by page with
pypdf. A PDF with no text layer (a scanned image) gives an empty string here;
the caller then sends it to OCR (see app/ocr.py).
"""

from __future__ import annotations

import io

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class ExtractionError(ValueError):
    """Raised when a file cannot be turned into usable text."""


def extract_text(filename_suffix: str, raw: bytes) -> str:
    suffix = filename_suffix.lower()
    if suffix == ".pdf":
        text = pdf_text_layer(raw)
        if not text:
            raise ExtractionError("PDF has no extractable text (it may be a scanned image)")
        return text
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ExtractionError("File must be UTF-8 text") from exc


def pdf_pages(raw: bytes) -> list[str]:
    """Return the embedded text of each page, in order ("" for a page with no text)."""
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            raise ExtractionError("Encrypted PDFs are not supported")
        return [(page.extract_text() or "").strip() for page in reader.pages]
    except PdfReadError as exc:
        raise ExtractionError("File is not a readable PDF") from exc


def pdf_text_layer(raw: bytes) -> str:
    """Return the PDF's embedded text, or "" if it has none (a scan)."""
    return "\n\n".join(p for p in pdf_pages(raw) if p)
