"""FastAPI service: ingest documents, list/delete them, and ask questions.

Any UI (Angular, React, mobile, plain HTML) calls these endpoints over HTTP.
Run with:  uvicorn app.main:app --reload
"""

from __future__ import annotations

import os
import re
from dataclasses import replace
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.embeddings import EmbeddingError, embedder_from_env
from app.extract import ExtractionError, extract_text, pdf_pages
from app.generator import NO_ANSWER, ClaudeGenerator, Generator
from app.ocr import Ocr, OcrError, OcrStatus, TextractOcr
from app.retriever import hybrid_search
from app.store import DocumentStore, storage_from_env
from app.uploads import (
    MAX_PDF_BYTES,
    S3UploadStorage,
    UploadError,
    UploadStorage,
    key_for_upload_id,
    new_upload_key,
    pdf_key_for_doc,
)

ALLOWED_SUFFIXES = {".txt", ".md", ".pdf"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB per file


class TextDocument(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=MAX_UPLOAD_BYTES)


class PresignRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class FromUploadRequest(BaseModel):
    upload_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=200)
    pages_per_sheet: int = Field(default=1, ge=1, le=2)  # 2 = each PDF page holds two book pages


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    doc_id: str
    doc_name: str
    chunk_id: str
    text: str
    score: float
    page: int | None = None  # PDF page number, when the document is a PDF
    printed_pages: list[int] | None = None  # printed book pages on that PDF page
    pdf_url: str | None = None  # temporary link that opens the PDF at that page


class AskResponse(BaseModel):
    answer: str
    grounded: bool  # False when the answer is NO_ANSWER
    sources: list[Source]


def _one_passage_per_page(hits: list) -> list:
    # Passages from the same PDF page are merged into one, so a page is shown once as a source.
    # The merged passage keeps the best score and the text of every chunk on that page, in order.
    merged: dict[tuple, object] = {}
    order: list[tuple] = []
    for h in hits:
        if h.page is None:
            key = ("chunk", h.chunk_id)
        else:
            key = ("page", h.doc_id, h.page)
        if key not in merged:
            merged[key] = h
            order.append(key)
        else:
            first = merged[key]
            merged[key] = replace(first, text=f"{first.text}\n{h.text}", score=max(first.score, h.score))
    return [merged[k] for k in order]


def _ingest_pdf(
    store: DocumentStore,
    uploads: UploadStorage,
    name: str,
    pages: list[str],
    upload_key: str,
    pages_per_sheet: int = 1,
) -> dict:
    # Ingest the PDF page by page, keep a copy of the PDF for page links, then drop the temporary upload.
    try:
        result = store.add_pages(name, pages, pages_per_sheet=pages_per_sheet)
    except EmbeddingError:
        raise HTTPException(503, "Could not index this document right now. Try again.")
    pdf_key = pdf_key_for_doc(result["doc_id"])
    uploads.copy(upload_key, pdf_key)
    store.set_pdf_key(result["doc_id"], pdf_key)
    uploads.delete(upload_key)
    return result


def _ingest(store: DocumentStore, name: str, text: str) -> dict:
    # Shared rule for both upload endpoints: text must not be blank.
    if not text.strip():
        raise HTTPException(400, "Document is empty")
    try:
        return store.add(name, text)
    except EmbeddingError:
        raise HTTPException(503, "Could not index this document right now. Try again.")


def create_app(
    store: DocumentStore | None = None,
    generator: Generator | None = None,
    upload_storage: UploadStorage | None = None,
    ocr: Ocr | None = None,
) -> FastAPI:
    """Build the app. Tests pass in their own store and a fake generator."""
    # The Swagger UI page is off by default so the service is API-only.
    # Set SWADHYAY_DOCS=1 to turn it on while developing.
    show_docs = os.getenv("SWADHYAY_DOCS") == "1"
    app = FastAPI(
        title="Swadhyay",
        version="1.0.0",
        docs_url="/docs" if show_docs else None,
        redoc_url="/redoc" if show_docs else None,
    )
    # With GEMINI_API_KEY set, chunks get meaning-vectors so questions can match by meaning.
    app.state.store = store or DocumentStore(
        storage_from_env(os.environ), embedder=embedder_from_env(os.environ)
    )
    # Passages below this similarity to the question are ignored (tune with live tests).
    app.state.min_similarity = float(os.getenv("RAG_MIN_SIMILARITY", "0.6"))
    # Large PDF uploads go to this S3 bucket. Not configured means the presign endpoints answer 503.
    upload_bucket = os.getenv("RAG_UPLOAD_BUCKET")
    app.state.uploads = upload_storage or (S3UploadStorage(upload_bucket) if upload_bucket else None)
    # Scanned PDFs are read by Textract from the same bucket. Without a bucket, scans are rejected.
    app.state.ocr = ocr or (TextractOcr(upload_bucket) if upload_bucket else None)
    app.state.generator = generator  # created lazily on first question if None

    # Browsers on other origins (the Swadhyay-UI site) may call this API.
    # ALLOWED_ORIGINS is a comma-separated list, for example https://d1234.cloudfront.net
    origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type"],
        )

    def get_store(request: Request) -> DocumentStore:
        return request.app.state.store

    def get_generator(request: Request) -> Generator:
        if request.app.state.generator is None:
            request.app.state.generator = ClaudeGenerator()
        return request.app.state.generator

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/documents", status_code=201)
    async def upload_document(
        file: UploadFile = File(...), store: DocumentStore = Depends(get_store)
    ) -> dict:
        # Multipart upload of a .txt or .md file.
        name = file.filename or "untitled.txt"
        if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
            raise HTTPException(400, f"Only {', '.join(sorted(ALLOWED_SUFFIXES))} files are accepted")
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 5 MB")
        try:
            text = extract_text(Path(name).suffix, raw)
        except ExtractionError as exc:
            raise HTTPException(400, str(exc))
        return _ingest(store, name, text)

    def get_uploads(request: Request) -> UploadStorage:
        if request.app.state.uploads is None:
            raise HTTPException(503, "Large uploads are not configured on this server")
        return request.app.state.uploads

    @app.post("/uploads/presign")
    def presign_pdf(body: PresignRequest, uploads: UploadStorage = Depends(get_uploads)) -> dict:
        # Step 1 of a large PDF upload: give the browser a signed S3 form to post the file to.
        if not body.name.lower().endswith(".pdf"):
            raise HTTPException(400, "Only .pdf files can be uploaded this way")
        upload_id, key = new_upload_key()
        form = uploads.presign_post(key)
        return {"upload_id": upload_id, "url": form["url"], "fields": form["fields"], "max_bytes": MAX_PDF_BYTES}

    def get_uploads_optional(request: Request) -> UploadStorage | None:
        return request.app.state.uploads

    def get_ocr(request: Request) -> Ocr | None:
        return request.app.state.ocr

    @app.post("/documents/from-upload", status_code=201)
    def ingest_upload(
        body: FromUploadRequest,
        store: DocumentStore = Depends(get_store),
        uploads: UploadStorage = Depends(get_uploads),
        ocr: Ocr | None = Depends(get_ocr),
    ):
        # Step 2: read the PDF the browser put in S3, extract its text, and ingest it.
        if not body.name.lower().endswith(".pdf"):
            raise HTTPException(400, "Only .pdf files can be uploaded this way")
        try:
            key = key_for_upload_id(body.upload_id)
            raw = uploads.read(key, MAX_PDF_BYTES)
            pages = pdf_pages(raw)
        except (UploadError, ExtractionError) as exc:
            raise HTTPException(400, str(exc))

        if any(p.strip() for p in pages):
            return _ingest_pdf(store, uploads, body.name, pages, key, body.pages_per_sheet)

        # No text layer, so this is a scan. Textract reads it in the background; the client polls.
        if ocr is None:
            raise HTTPException(400, "This PDF is a scan (no text layer), and OCR is not configured")
        try:
            job_id = ocr.start(key)
        except Exception:
            raise HTTPException(502, "Could not start reading the scan. Try again.")
        return JSONResponse(
            {"status": "processing", "job_id": job_id, "upload_id": body.upload_id, "name": body.name},
            status_code=202,
        )

    @app.get("/documents/ocr/{job_id}")
    def ocr_status(
        job_id: str,
        upload_id: str,
        name: str,
        pages_per_sheet: int = 1,
        store: DocumentStore = Depends(get_store),
        uploads: UploadStorage = Depends(get_uploads),
        ocr: Ocr | None = Depends(get_ocr),
    ):
        # Step 3 for scans: check the Textract job; when it has finished, ingest the text.
        if ocr is None:
            raise HTTPException(400, "OCR is not configured")
        try:
            key = key_for_upload_id(upload_id)
        except UploadError as exc:
            raise HTTPException(400, str(exc))
        if not uploads.exists(key):
            # Either already ingested (the copy is deleted then) or never uploaded
            raise HTTPException(404, "Upload not found, or already ingested")
        try:
            status, pages = ocr.status(job_id)
        except OcrError as exc:
            raise HTTPException(422, str(exc))
        if status == OcrStatus.IN_PROGRESS:
            return JSONResponse({"status": "processing"}, status_code=202)
        if not any(p.strip() for p in pages):
            uploads.delete(key)
            raise HTTPException(400, "No text could be read from this scan")
        return JSONResponse(_ingest_pdf(store, uploads, name, pages, key, pages_per_sheet), status_code=201)

    @app.post("/documents/reindex")
    def reindex(store: DocumentStore = Depends(get_store)) -> dict:
        # Adds meaning-vectors to documents saved before semantic search was turned on.
        try:
            return {"embedded": store.reindex()}
        except EmbeddingError:
            raise HTTPException(503, "Embedding service is unavailable. Try again.")

    @app.post("/documents/text", status_code=201)
    def upload_text(body: TextDocument, store: DocumentStore = Depends(get_store)) -> dict:
        # JSON upload: send the document text directly, no file or multipart needed.
        return _ingest(store, body.name, body.text)

    @app.get("/documents")
    def list_documents(store: DocumentStore = Depends(get_store)) -> list[dict]:
        return store.list_docs()

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_document(
        doc_id: str,
        store: DocumentStore = Depends(get_store),
        uploads: UploadStorage | None = Depends(get_uploads_optional),
    ) -> None:
        pdf_key = store.pdf_key(doc_id)
        if not store.delete(doc_id):
            raise HTTPException(404, "Document not found")
        if pdf_key and uploads is not None:
            uploads.delete(pdf_key)  # the kept PDF goes with the document

    @app.post("/ask", response_model=AskResponse)
    def ask(
        request: Request,
        body: AskRequest,
        store: DocumentStore = Depends(get_store),
        generator: Generator = Depends(get_generator),
    ) -> AskResponse:
        try:
            query_vector = store.embed_query(body.question)
        except EmbeddingError:
            raise HTTPException(503, "Search is temporarily unavailable. Try again.")
        hits = hybrid_search(
            body.question,
            store.all_chunks(),
            query_vector,
            top_k=body.top_k,
            min_similarity=request.app.state.min_similarity,
        )

        # No keyword match in any document: do not call the LLM at all.
        if not hits:
            return AskResponse(answer=NO_ANSWER, grounded=False, sources=[])

        hits = _one_passage_per_page(hits)
        answer = generator.answer(body.question, [h.text for h in hits])
        grounded = answer != NO_ANSWER
        if not grounded:
            return AskResponse(answer=answer, grounded=False, sources=[])
        # Show only the passages the answer cites ([1], [2] ...), so sources match the answer.
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        if cited:
            hits = [h for i, h in enumerate(hits, start=1) if i in cited]
        uploads = request.app.state.uploads
        links: dict[str, str | None] = {}  # one temporary link per PDF, shared by its sources
        sources = []
        for h in hits:
            pdf_url = None
            if h.page is not None and uploads is not None:
                if h.doc_id not in links:
                    pdf_key = store.pdf_key(h.doc_id)
                    links[h.doc_id] = uploads.presign_get(pdf_key) if pdf_key else None
                if links[h.doc_id]:
                    pdf_url = f"{links[h.doc_id]}#page={h.page}"
            sources.append(
                Source(
                    doc_id=h.doc_id, doc_name=h.doc_name, chunk_id=h.chunk_id, text=h.text,
                    score=h.score, page=h.page, printed_pages=h.printed, pdf_url=pdf_url,
                )
            )
        return AskResponse(answer=answer, grounded=True, sources=sources)

    return app


app = create_app()
