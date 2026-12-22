"""Scanned-PDF tests. Textract and S3 are fakes, so no AWS calls are made."""

from fastapi.testclient import TestClient

from app.main import create_app
from app.ocr import OcrError
from app.store import DocumentStore
from tests.test_rag import FakeGenerator, make_pdf
from tests.test_uploads import FakeUploads


class FakeOcr:
    """Starts a job, reports IN_PROGRESS for `pending_polls` checks, then SUCCEEDED with text."""

    def __init__(self, text="Satya means truthful speech", pending_polls=1, fail=False):
        self.text = text
        self.pending_polls = pending_polls
        self.fail = fail
        self.started: list[str] = []

    def start(self, key):
        self.started.append(key)
        return "job-123"

    def status(self, job_id):
        if self.fail:
            raise OcrError("Textract could not read this file")
        if self.pending_polls > 0:
            self.pending_polls -= 1
            return "IN_PROGRESS", []
        return "SUCCEEDED", [self.text]  # one page


def make_client(ocr):
    uploads = FakeUploads()
    client = TestClient(
        create_app(store=DocumentStore(None), generator=FakeGenerator(), upload_storage=uploads, ocr=ocr)
    )
    return client, uploads


def upload_scan(client, uploads, upload_id_hint="scan"):
    presign = client.post("/uploads/presign", json={"name": "scan.pdf"}).json()
    # A PDF with no text layer: the page's text stream is empty
    uploads.objects[uploads.presigned[-1]] = make_pdf("")
    return presign["upload_id"]


def test_scan_starts_ocr_job_and_returns_202():
    ocr = FakeOcr()
    client, uploads = make_client(ocr)
    upload_id = upload_scan(client, uploads)

    r = client.post("/documents/from-upload", json={"upload_id": upload_id, "name": "scan.pdf"})

    assert r.status_code == 202
    assert r.json()["status"] == "processing"
    assert r.json()["job_id"] == "job-123"
    assert len(ocr.started) == 1
    # The PDF copy stays until the text is ingested
    assert uploads.presigned[-1] in uploads.objects


def test_polling_then_ingests_scan_text_and_deletes_copy():
    ocr = FakeOcr(pending_polls=2)
    client, uploads = make_client(ocr)
    upload_id = upload_scan(client, uploads)
    job = client.post("/documents/from-upload", json={"upload_id": upload_id, "name": "scan.pdf"}).json()

    url = f"/documents/ocr/{job['job_id']}?upload_id={upload_id}&name=scan.pdf"
    assert client.get(url).status_code == 202  # still reading
    assert client.get(url).status_code == 202
    done = client.get(url)

    assert done.status_code == 201
    assert done.json()["name"] == "scan.pdf"
    # The temporary upload is gone; only the kept copy under pdfs/ remains
    assert [k.split('/')[0] for k in uploads.objects] == ["pdfs"]
    assert client.post("/ask", json={"question": "What is satya?"}).json()["grounded"] is True


def test_second_poll_after_ingest_is_not_found():
    ocr = FakeOcr(pending_polls=0)
    client, uploads = make_client(ocr)
    upload_id = upload_scan(client, uploads)
    job = client.post("/documents/from-upload", json={"upload_id": upload_id, "name": "scan.pdf"}).json()
    url = f"/documents/ocr/{job['job_id']}?upload_id={upload_id}&name=scan.pdf"

    assert client.get(url).status_code == 201
    assert client.get(url).status_code == 404  # no duplicate document


def test_failed_textract_job_is_reported():
    client, uploads = make_client(FakeOcr(fail=True))
    upload_id = upload_scan(client, uploads)
    job = client.post("/documents/from-upload", json={"upload_id": upload_id, "name": "scan.pdf"}).json()

    r = client.get(f"/documents/ocr/{job['job_id']}?upload_id={upload_id}&name=scan.pdf")
    assert r.status_code == 422


def test_scan_without_ocr_configured_is_rejected():
    client, uploads = make_client(ocr=None)
    upload_id = upload_scan(client, uploads)
    r = client.post("/documents/from-upload", json={"upload_id": upload_id, "name": "scan.pdf"})
    assert r.status_code == 400
    assert "OCR is not configured" in r.json()["detail"]
