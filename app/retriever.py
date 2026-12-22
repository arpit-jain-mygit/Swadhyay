"""Keyword search over chunks using BM25 (no embeddings, no extra API calls).

BM25 scores a chunk higher when it contains the question's words, more often,
and in a shorter chunk. It is simple, fast, and needs no external service,
which suits a component that must only use what it was given.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

K1 = 1.5
B = 0.75

# Common words that carry no meaning for search. Removing them keeps
# "what is the lesson of ahimsa" from matching every chunk that says "the".
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "the", "to", "what", "when",
    "where", "which", "who", "why", "with",
}


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    doc_id: str
    doc_name: str
    text: str
    score: float


def tokenize(text: str) -> list[str]:
    # Lower-case words only; drop stopwords.
    # Devanagari (Hindi) vowel signs are not \w characters, so the Devanagari block is added explicitly.
    return [t for t in re.findall(r"[\w\u0900-\u097F]+", text.lower()) if t not in STOPWORDS]


def search(query: str, chunks: list[dict], top_k: int = 4) -> list[Passage]:
    """Return up to top_k chunks that match the query, best first.

    chunks: list of dicts with keys chunk_id, doc_id, doc_name, text.
    Only chunks with a positive score are returned, so an unrelated question
    returns an empty list.
    """
    query_terms = set(tokenize(query))
    if not query_terms or not chunks:
        return []

    doc_tokens = [tokenize(c["text"]) for c in chunks]
    doc_count = len(chunks)
    avg_len = sum(len(t) for t in doc_tokens) / doc_count or 1.0

    # Document frequency: how many chunks contain each term.
    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        df.update(set(tokens))

    scored: list[Passage] = []
    for chunk, tokens in zip(chunks, doc_tokens):
        tf = Counter(tokens)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (doc_count - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            norm = freq * (K1 + 1) / (freq + K1 * (1 - B + B * len(tokens) / avg_len))
            score += idf * norm
        if score > 0:
            scored.append(
                Passage(chunk["chunk_id"], chunk["doc_id"], chunk["doc_name"], chunk["text"], score)
            )

    scored.sort(key=lambda p: p.score, reverse=True)
    return scored[:top_k]
