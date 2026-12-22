"""Holds ingested documents and their chunks, saved to a JSON file on disk.

Keeping the store on disk means documents survive a restart, so the
component does not have to be re-ingested every time the app starts.
"""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path

from app.chunker import chunk_text


class DocumentStore:
    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        # doc_id -> {"name": str, "chunks": [{"chunk_id", "doc_id", "doc_name", "text"}]}
        self._docs: dict[str, dict] = {}
        if path and path.exists():
            self._docs = json.loads(path.read_text(encoding="utf-8"))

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
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._docs), encoding="utf-8")
