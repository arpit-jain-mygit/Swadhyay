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
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol

log = logging.getLogger("swadhyay.embeddings")

MODEL = "gemini-embedding-001"
RETRIES_ON_RATE_LIMIT = 4  # free tier allows about 30k embedding tokens a minute; wait and retry
RATE_LIMIT_WAIT_SECONDS = 60  # one minute clears the per-minute window
DIMENSIONS = 768  # the model can return 3072; 768 keeps the stored store small and is still accurate
BATCH_SIZE = 20  # small batches stay under the per-minute token limit of the free tier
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
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[start : start + BATCH_SIZE], task))
        return vectors

    def _send(self, request) -> dict:
        for attempt in range(RETRIES_ON_RATE_LIMIT + 1):
            try:
                with self._opener(request, timeout=self._timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                # Google's error text explains the cause (for example an invalid key). It never contains our key.
                detail = exc.read()[:300]
                if exc.code == 429 and attempt < RETRIES_ON_RATE_LIMIT:
                    log.warning("Gemini rate limit hit, waiting before retry %s", attempt + 1)
                    self._sleep(RATE_LIMIT_WAIT_SECONDS)
                    continue
                log.error("Gemini returned HTTP %s: %s", exc.code, detail)
                raise EmbeddingError("Embedding service is unavailable") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                log.error("Gemini request failed: %s", exc)
                raise EmbeddingError("Embedding service is unavailable") from exc
        raise EmbeddingError("Embedding service is unavailable")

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
        data = self._send(request)

        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            log.error("Gemini reply had no usable embeddings; keys=%s", list(data)[:5])
            raise EmbeddingError("Embedding service returned an unexpected reply")
        try:
            return [normalize(e["values"]) for e in embeddings]
        except (KeyError, TypeError) as exc:
            log.error("Gemini reply item had an unexpected shape: %s", exc)
            raise EmbeddingError("Embedding service returned an unexpected reply") from exc


def embedder_from_env(env) -> GeminiEmbedder | None:
    key = env.get("GEMINI_API_KEY")
    return GeminiEmbedder(key) if key else None
