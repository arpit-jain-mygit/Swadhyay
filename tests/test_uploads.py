"""Large PDF upload tests. S3 is replaced by an in-memory fake, so no AWS calls are made."""

from fastapi.testclient import TestClient

from app.main import create_app
from app.store import DocumentStore
from app.uploads import MAX_PDF_BYTES, UploadError
from tests.test_rag import FakeGenerator, make_pdf


class FakeUploads:
    """Stands in for S3: presign_post returns a form, read/delete work on a dict."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.presigned: list[str] = []

    def presign_post(self, key):
        self.presigned.append(key)
        return {"url": "https://bucket.example.com/", "fields": {"key": key}}

    def read(self, key, max_bytes):
        if key not in self.objects:
            raise UploadError("Upload not found. Upload the file first.")
        if len(self.objects[key]) > max_bytes:
            raise UploadError("File is larger than 50 MB")
        return self.objects[key]

    def copy(self, source_key, dest_key):
        self.objects[dest_key] = self.objects[source_key]

    def delete(self, key):
        self.objects.pop(key, None)

    def exists(self, key):
        return key in self.objects

    def presign_get(self, key):
        return f"https://bucket.example.com/{key}?X-Amz-Expires=3600"


def make_client(uploads=None):
    uploads = uploads if uploads is not None else FakeUploads()
    client = TestClient(create_app(store=DocumentStore(None), generator=FakeGenerator(), upload_storage=uploads))
    return client, uploads


def test_presign_returns_form_and_upload_id():
    client, uploads = make_client()
    r = client.post("/uploads/presign", json={"name": "big.pdf"})
    assert r.status_code == 200
    body = r.json()
    assert body["max_bytes"] == MAX_PDF_BYTES
    assert body["fields"]["key"] == uploads.presigned[0]
    assert body["upload_id"] in uploads.presigned[0]


def test_presign_rejects_non_pdf():
    client, _ = make_client()
    assert client.post("/uploads/presign", json={"name": "notes.txt"}).status_code == 400


def test_from_upload_ingests_pdf_and_deletes_it():
    client, uploads = make_client()
    presign = client.post("/uploads/presign", json={"name": "satya.pdf"}).json()
    # Simulate the browser posting the PDF to S3
    uploads.objects[uploads.presigned[0]] = make_pdf("Satya means truthful speech")

    r = client.post("/documents/from-upload", json={"upload_id": presign["upload_id"], "name": "satya.pdf"})
    assert r.status_code == 201
    assert r.json()["chunk_count"] == 1
    # The temporary upload is gone; only the kept copy under pdfs/ remains
    assert [k.split('/')[0] for k in uploads.objects] == ["pdfs"]

    answer = client.post("/ask", json={"question": "What is satya?"}).json()
    assert answer["grounded"] is True


def test_from_upload_rejects_unknown_upload():
    client, _ = make_client()
    r = client.post("/documents/from-upload", json={"upload_id": "3f2a1c4e-0000-4000-8000-000000000000", "name": "x.pdf"})
    assert r.status_code == 400


def test_from_upload_rejects_non_uuid_key():
    # A client must not be able to point the API at any other S3 object
    client, _ = make_client()
    r = client.post("/documents/from-upload", json={"upload_id": "../store", "name": "x.pdf"})
    assert r.status_code == 400


def test_upload_routes_answer_503_when_not_configured(monkeypatch):
    monkeypatch.delenv("RAG_UPLOAD_BUCKET", raising=False)
    client = TestClient(create_app(store=DocumentStore(None), generator=FakeGenerator()))
    assert client.post("/uploads/presign", json={"name": "a.pdf"}).status_code == 503
