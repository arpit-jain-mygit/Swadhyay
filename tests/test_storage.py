"""Storage tests. The S3 client is a fake, so no AWS calls are made."""

import io
import json

from botocore.exceptions import ClientError

from app.store import DocumentStore, LocalFileStorage, S3Storage, storage_from_env


class FakeS3:
    """Keeps objects in a dict, shaped like the boto3 S3 client calls we use."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[Key] = Body


def test_s3_store_survives_a_new_instance():
    fake = FakeS3()
    first = DocumentStore(S3Storage("bucket", "store.json", client=fake))
    first.add("notes", "Satya means truthful speech.")

    # A new store reading the same bucket (like a fresh Lambda) sees the document.
    second = DocumentStore(S3Storage("bucket", "store.json", client=fake))
    assert [d["name"] for d in second.list_docs()] == ["notes"]
    assert json.loads(fake.objects["store.json"])  # stored as JSON


def test_s3_store_starts_empty_when_object_missing():
    store = DocumentStore(S3Storage("bucket", "store.json", client=FakeS3()))
    assert store.list_docs() == []


def test_s3_delete_is_saved():
    fake = FakeS3()
    store = DocumentStore(S3Storage("bucket", "store.json", client=fake))
    doc = store.add("notes", "Ahimsa is the highest duty.")
    store.delete(doc["doc_id"])
    assert DocumentStore(S3Storage("bucket", "store.json", client=fake)).list_docs() == []


def test_storage_from_env_picks_s3_when_bucket_set():
    storage = storage_from_env({"RAG_S3_BUCKET": "my-bucket"})
    assert isinstance(storage, S3Storage)


def test_storage_from_env_defaults_to_local_file(tmp_path):
    storage = storage_from_env({"RAG_STORE_PATH": str(tmp_path / "s.json")})
    assert isinstance(storage, LocalFileStorage)


def test_lambda_handler_serves_health():
    from app.lambda_handler import handler

    event = {
        "version": "2.0",
        "routeKey": "$default",
        "rawPath": "/health",
        "rawQueryString": "",
        "headers": {},
        "requestContext": {
            "http": {"method": "GET", "path": "/health", "sourceIp": "127.0.0.1", "userAgent": "test"},
            "stage": "$default",
        },
        "isBase64Encoded": False,
    }
    response = handler(event, None)
    assert response["statusCode"] == 200
    assert json.loads(response["body"]) == {"status": "ok"}


def test_cors_allows_only_configured_origin(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("ALLOWED_ORIGINS", "https://ui.example.com")
    client = TestClient(create_app(store=DocumentStore(None), generator=None))
    ok = client.get("/health", headers={"Origin": "https://ui.example.com"})
    assert ok.headers.get("access-control-allow-origin") == "https://ui.example.com"
    other = client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in other.headers
