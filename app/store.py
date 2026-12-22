"""Holds ingested documents and their chunks.

The whole document set is kept as one JSON object. Where that object lives is
a storage choice:
- LocalFileStorage: a file on disk (local development).
- S3Storage: one object in an S3 bucket (AWS, including Lambda, whose disk is temporary).
"""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Protocol

from app.chunker import chunk_text
from app.embeddings import DOCUMENT, Embedder
from app.layout import printed_pages


class Storage(Protocol):
    def load(self) -> dict: ...
    def save(self, docs: dict) -> None: ...


class LocalFileStorage:
    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> dict:
        if not self._path.exists():
            return {}
        return json.loads(self._path.read_text(encoding="utf-8"))

    def save(self, docs: dict) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(docs), encoding="utf-8")


class S3Storage:
    """Stores the document set as one JSON object: s3://<bucket>/<key>."""

    def __init__(self, bucket: str, key: str = "store.json", client=None) -> None:
        self._bucket = bucket
        self._key = key
        self._client = client  # created lazily so tests can pass a fake

    @property
    def client(self):
        if self._client is None:
            import boto3

            self._client = boto3.client("s3")
        return self._client

    def load(self) -> dict:
        from botocore.exceptions import ClientError

        try:
            obj = self.client.get_object(Bucket=self._bucket, Key=self._key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                return {}  # first run: nothing ingested yet
            raise
        return json.loads(obj["Body"].read().decode("utf-8"))

    def save(self, docs: dict) -> None:
        self.client.put_object(
            Bucket=self._bucket,
            Key=self._key,
            Body=json.dumps(docs).encode("utf-8"),
            ContentType="application/json",
        )


class DocumentStore:
    def __init__(self, storage: Storage | None = None, embedder: Embedder | None = None) -> None:
        self._storage = storage
        self._embedder = embedder  # None means keyword search only
        self._lock = threading.Lock()
        # doc_id -> {"name": str, "chunks": [{"chunk_id", "doc_id", "doc_name", "text", "vector"?}]}
        self._docs: dict[str, dict] = storage.load() if storage else {}

    @property
    def has_embedder(self) -> bool:
        return self._embedder is not None

    def embed_query(self, question: str) -> list[float] | None:
        if self._embedder is None:
            return None
        return self._embedder.embed([question], task="RETRIEVAL_QUERY")[0]

    def add(self, name: str, text: str) -> dict:
        """Ingest plain text (no page numbers)."""
        return self._add(name, [(None, text)])

    def add_pages(
        self, name: str, pages: list[str], pdf_key: str | None = None, pages_per_sheet: int = 1
    ) -> dict:
        """Ingest a PDF's text page by page, so every chunk knows its PDF page number.

        pages[i] is PDF page i + 1. pdf_key is the S3 copy of the PDF, if kept.
        pages_per_sheet=2 means each PDF page holds two printed book pages.
        """
        parts = [(i + 1, t) for i, t in enumerate(pages) if t.strip()]
        return self._add(name, parts, pdf_key, pages_per_sheet)

    def _add(
        self,
        name: str,
        parts: list[tuple[int | None, str]],
        pdf_key: str | None = None,
        pages_per_sheet: int = 1,
    ) -> dict:
        doc_id = str(uuid.uuid4())
        pieces = [(page, piece) for page, text in parts for piece in chunk_text(text)]
        chunks = [
            {
                "chunk_id": f"{doc_id}:{i}",
                "doc_id": doc_id,
                "doc_name": name,
                "text": piece,
                "page": page,
                "printed": printed_pages(page, pages_per_sheet) if page else None,
            }
            for i, (page, piece) in enumerate(pieces)
        ]
        # Embed before saving: if the embedding service fails, nothing is stored half-done.
        self._attach_vectors(chunks)
        with self._lock:
            self._docs[doc_id] = {"name": name, "chunks": chunks, "pdf_key": pdf_key}
            self._save()
        return {"doc_id": doc_id, "name": name, "chunk_count": len(chunks)}

    def pdf_key(self, doc_id: str) -> str | None:
        with self._lock:
            doc = self._docs.get(doc_id)
            return doc.get("pdf_key") if doc else None

    def set_pdf_key(self, doc_id: str, pdf_key: str) -> None:
        with self._lock:
            if doc_id in self._docs:
                self._docs[doc_id]["pdf_key"] = pdf_key
                self._save()

    def list_docs(self) -> list[dict]:
        with self._lock:
            return [
                {"doc_id": d, "name": v["name"], "chunk_count": len(v["chunks"])}
                for d, v in self._docs.items()
            ]

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._docs:
                return False
            del self._docs[doc_id]
            self._save()
            return True

    def all_chunks(self) -> list[dict]:
        with self._lock:
            return [c for v in self._docs.values() for c in v["chunks"]]

    def reindex(self) -> int:
        # Gives vectors to chunks saved before semantic search was turned on.
        if self._embedder is None:
            return 0
        with self._lock:
            missing = [c for v in self._docs.values() for c in v["chunks"] if "vector" not in c]
        self._attach_vectors(missing)
        with self._lock:
            self._save()
        return len(missing)

    def _attach_vectors(self, chunks: list[dict]) -> None:
        if self._embedder is None or not chunks:
            return
        vectors = self._embedder.embed([c["text"] for c in chunks], task=DOCUMENT)
        for chunk, vector in zip(chunks, vectors):
            chunk["vector"] = vector

    def _save(self) -> None:
        if self._storage:
            self._storage.save(self._docs)


def storage_from_env(env) -> Storage:
    """Pick S3 when RAG_S3_BUCKET is set (AWS), otherwise a local file."""
    bucket = env.get("RAG_S3_BUCKET")
    if bucket:
        return S3Storage(bucket, key=env.get("RAG_S3_KEY", "store.json"))
    return LocalFileStorage(Path(env.get("RAG_STORE_PATH", "data/store.json")))
