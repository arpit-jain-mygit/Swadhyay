"""Turns text into vectors with Google's Gemini embedding model.

Similar meanings get similar vectors, so a question can match a passage that
uses different words (for example "वंदना" and "नवाऊँ"). The model is called
over HTTPS with the standard library, so no extra package is needed.

Needs the GEMINI_API_KEY environment variable. Without it the service runs
keyword search only.
"""

from __future__ import annotations

import json
import logging
import math
import os
import urllib.error
import urllib.request
from typing import Callable, Protocol

log = logging.getLogger("swadhyay.embeddings")

MODEL = "gemini-embedding-001"
DIMENSIONS = 768  # the model can return 3072; 768 keeps the stored store small and is still accurate
BATCH_SIZE = 100  # batchEmbedContents accepts up to 100 texts per call
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"

DOCUMENT = "RETRIEVAL_DOCUMENT"  # used when storing a passage
QUERY = "RETRIEVAL_QUERY"  # used when embedding a question


class EmbeddingError(Exception):
    """The embedding service could not be reached or returned an error."""


class Embedder(Protocol):
    def embed(self, texts: list[str], task: str) -> list[list[float]]: ...


def normalize(vector: list[float]) -> list[float]:
    # Unit length, so a dot product equals cosine similarity.
    length = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [round(v / length, 5) for v in vector]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class GeminiEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str = MODEL,
        timeout: float = 30.0,
        opener: Callable | None = None,  # tests pass a fake so no network call is made
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[start : start + BATCH_SIZE], task))
        return vectors

    def _embed_batch(self, texts: list[str], task: str) -> list[list[float]]:
        model_name = f"models/{self._model}"
        body = {
            "requests": [
                {
                    "model": model_name,
                    "content": {"parts": [{"text": t}]},
                    "taskType": task,
                    "outputDimensionality": DIMENSIONS,
                }
                for t in texts
            ]
        }
        # The key goes in a header, not the URL, so it does not appear in logs.
        request = urllib.request.Request(
            API_URL.format(model=self._model),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self._api_key},
            method="POST",
        )
        try:
            with self._opener(request, timeout=self._timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Google's error text explains the cause (for example an invalid key). It never contains our key.
            log.error("Gemini returned HTTP %s: %s", exc.code, exc.read()[:500])
            raise EmbeddingError("Embedding service is unavailable") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            log.error("Gemini request failed: %s", exc)
            raise EmbeddingError("Embedding service is unavailable") from exc

        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise EmbeddingError("Embedding service returned an unexpected reply")
        return [normalize(e["values"]) for e in embeddings]


def embedder_from_env(env) -> GeminiEmbedder | None:
    key = env.get("GEMINI_API_KEY")
    return GeminiEmbedder(key) if key else None
