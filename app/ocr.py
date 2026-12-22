"""Reads text from scanned PDFs with Amazon Textract's asynchronous API.

Textract reads the PDF straight from the uploads bucket. Starting a job returns
at once with a job id; the job runs in the background and is checked later.
Multi-page scans need this asynchronous API, not the single-page one.
"""

from __future__ import annotations

from typing import Protocol


class OcrError(RuntimeError):
    """Raised when Textract could not read the document."""


class OcrStatus:
    IN_PROGRESS = "IN_PROGRESS"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class Ocr(Protocol):
    def start(self, key: str) -> str: ...
    def status(self, job_id: str) -> tuple[str, str]: ...


class TextractOcr:
    def __init__(self, bucket: str, client=None) -> None:
        self._bucket = bucket
        self._client = client  # created lazily so tests can pass a fake

    @property
    def client(self):
        if self._client is None:
            import os

            import boto3

            self._client = boto3.client("textract", region_name=os.getenv("AWS_REGION", "ap-south-1"))
        return self._client

    def start(self, key: str) -> str:
        response = self.client.start_document_text_detection(
            DocumentLocation={"S3Object": {"Bucket": self._bucket, "Name": key}}
        )
        return response["JobId"]

    def status(self, job_id: str) -> tuple[str, str]:
        """Return (status, text). Text is filled only when the job has succeeded.

        Textract returns results in pages, so every page is read and joined.
        """
        lines: list[str] = []
        status = OcrStatus.IN_PROGRESS
        token = None
        while True:
            kwargs = {"JobId": job_id}
            if token:
                kwargs["NextToken"] = token
            response = self.client.get_document_text_detection(**kwargs)
            status = response["JobStatus"]
            if status == OcrStatus.FAILED:
                raise OcrError(response.get("StatusMessage", "Textract could not read this file"))
            if status == OcrStatus.IN_PROGRESS:
                return status, ""
            lines += [b["Text"] for b in response.get("Blocks", []) if b.get("BlockType") == "LINE"]
            token = response.get("NextToken")
            if not token:
                break
        return status, "\n".join(lines)
