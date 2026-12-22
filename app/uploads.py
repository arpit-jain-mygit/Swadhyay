"""Large PDF uploads that go straight to S3, bypassing the 6 MB Lambda request limit.

Flow:
1. The client asks the API for a presigned S3 POST (size limit enforced by S3).
2. The client uploads the PDF straight to S3 using the returned URL and fields.
3. The client asks the API to ingest that upload; the API reads it from S3,
   extracts the text, and deletes the upload object.
"""

from __future__ import annotations

import uuid
from typing import Protocol

MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB
PRESIGN_EXPIRES_SECONDS = 600     # 10 minutes to finish the upload
UPLOAD_PREFIX = "uploads/"  # temporary copies, deleted after ingest (1-day lifecycle rule)
PDF_PREFIX = "pdfs/"  # the kept copy of each ingested PDF, so its pages can be opened
LINK_EXPIRES_SECONDS = 3600  # a page link works for one hour


class UploadError(ValueError):
    """Raised when an upload is missing, too large or not a PDF."""


class UploadStorage(Protocol):
    def presign_post(self, key: str) -> dict: ...
    def read(self, key: str, max_bytes: int) -> bytes: ...
    def copy(self, source_key: str, dest_key: str) -> None: ...
    def delete(self, key: str) -> None: ...
    def exists(self, key: str) -> bool: ...
    def presign_get(self, key: str) -> str: ...


class S3UploadStorage:
    def __init__(self, bucket: str, client=None) -> None:
        self._bucket = bucket
        self._client = client  # created lazily so tests can pass a fake

    @property
    def client(self):
        if self._client is None:
            import os

            import boto3
            from botocore.config import Config

            # Regional endpoint and SigV4: browsers posting to a global S3 URL get a 307 redirect
            self._client = boto3.client(
                "s3",
                region_name=os.getenv("AWS_REGION", "ap-south-1"),
                config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
            )
        return self._client

    def presign_post(self, key: str) -> dict:
        # S3 enforces the size range, so the browser cannot send more than MAX_PDF_BYTES.
        return self.client.generate_presigned_post(
            Bucket=self._bucket,
            Key=key,
            Fields={"Content-Type": "application/pdf"},
            Conditions=[
                {"Content-Type": "application/pdf"},
                ["content-length-range", 1, MAX_PDF_BYTES],
            ],
            ExpiresIn=PRESIGN_EXPIRES_SECONDS,
        )

    def read(self, key: str, max_bytes: int) -> bytes:
        from botocore.exceptions import ClientError

        try:
            head = self.client.head_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                raise UploadError("Upload not found. Upload the file first.") from exc
            raise
        if head["ContentLength"] > max_bytes:
            raise UploadError("File is larger than 50 MB")
        obj = self.client.get_object(Bucket=self._bucket, Key=key)
        return obj["Body"].read()

    def copy(self, source_key: str, dest_key: str) -> None:
        self.client.copy_object(
            Bucket=self._bucket, Key=dest_key, CopySource={"Bucket": self._bucket, "Key": source_key}
        )

    def presign_get(self, key: str) -> str:
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self._bucket, "Key": key},
            ExpiresIn=LINK_EXPIRES_SECONDS,
        )

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self._bucket, Key=key)

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True


def new_upload_key() -> tuple[str, str]:
    """Return (upload_id, S3 key) for a new PDF upload."""
    upload_id = str(uuid.uuid4())
    return upload_id, f"{UPLOAD_PREFIX}{upload_id}.pdf"


def pdf_key_for_doc(doc_id: str) -> str:
    # The kept PDF is named by document id, which only the server creates.
    return f"{PDF_PREFIX}{doc_id}.pdf"


def key_for_upload_id(upload_id: str) -> str:
    # Accept only a UUID, so a client cannot point the API at any other S3 object.
    try:
        uuid.UUID(upload_id)
    except ValueError as exc:
        raise UploadError("Invalid upload id") from exc
    return f"{UPLOAD_PREFIX}{upload_id}.pdf"
