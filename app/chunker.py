"""Splits document text into small chunks that the retriever can search.

Why chunks? An LLM should only see the few passages that matter for a
question, not a whole 200-page document. We split on blank lines (paragraphs)
and pack paragraphs together until a chunk reaches a size limit.
"""

from __future__ import annotations

import re

DEFAULT_MAX_CHARS = 400


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    # Step 1: normalise line endings and split into paragraphs on blank lines.
    normalised = text.replace("\r\n", "\n").strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalised) if p.strip()]

    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        # Step 2: a paragraph longer than the limit is hard-split into pieces.
        for piece in _hard_split(paragraph, max_chars):
            # Step 3: add the piece to the current chunk if it still fits.
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) <= max_chars:
                current = candidate
            else:
                # Otherwise close the current chunk and start a new one.
                if current:
                    chunks.append(current)
                current = piece

    if current:
        chunks.append(current)
    return chunks


def _hard_split(paragraph: str, max_chars: int) -> list[str]:
    # A long paragraph (for example a scanned page, which has no blank lines) is split
    # at line breaks first, so a chunk keeps whole lines. Only a single line that is
    # still too long is cut by characters.
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: list[str] = []
    current = ""
    for line in paragraph.split("\n"):
        for part in _cut(line, max_chars):
            candidate = f"{current}\n{part}" if current else part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                pieces.append(current)
                current = part
    if current:
        pieces.append(current)
    return pieces


def _cut(line: str, max_chars: int) -> list[str]:
    if len(line) <= max_chars:
        return [line]
    return [line[i : i + max_chars] for i in range(0, len(line), max_chars)]
