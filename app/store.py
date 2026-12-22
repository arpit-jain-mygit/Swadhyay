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
    def __init__(self, storage: Storage | None = None) -> None:
        self._storage = storage
        self._lock = threading.Lock()
        # doc_id -> {"name": str, "chunks": [{"chunk_id", "doc_id", "doc_name", "text"}]}
        self._docs: dict[str, dict] = storage.load() if storage else {}

    def add(self, name: str, text: str) -> dict:
        doc_id = str(uuid.uuid4())
        chunks = [
            {"chunk_id": f"{doc_id}:{i}", "doc_id": doc_id, "doc_name": name, "text": c}
            for i, c in enumerate(chunk_text(text))
        ]
        with self._lock:
            self._docs[doc_id] = {"name": name, "chunks": chunks}
            self._save()
        return {"doc_id": doc_id, "name": name, "chunk_count": len(chunks)}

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

    def _save(self) -> None:
        if self._storage:
            self._storage.save(self._docs)


def storage_from_env(env) -> Storage:
    """Pick S3 when RAG_S3_BUCKET is set (AWS), otherwise a local file."""
    bucket = env.get("RAG_S3_BUCKET")
    if bucket:
        return S3Storage(bucket, key=env.get("RAG_S3_KEY", "store.json"))
    return LocalFileStorage(Path(env.get("RAG_STORE_PATH", "data/store.json")))
