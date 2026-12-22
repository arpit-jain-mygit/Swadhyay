"""Splits document text into small chunks that the retriever can search.

Why chunks? An LLM should only see the few passages that matter for a
question, not a whole 200-page document. We split on blank lines (paragraphs)
and pack paragraphs together until a chunk reaches a size limit.
"""

from __future__ import annotations

import re

DEFAULT_MAX_CHARS = 800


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
    # Cut a long paragraph into slices of at most max_chars characters.
    if len(paragraph) <= max_chars:
        return [paragraph]
    return [paragraph[i : i + max_chars] for i in range(0, len(paragraph), max_chars)]
