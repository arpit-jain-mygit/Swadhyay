"""Offline tests. The LLM is replaced with a fake, so no API calls are made."""

from fastapi.testclient import TestClient

from app.chunker import chunk_text
from app.generator import NO_ANSWER, build_user_message
from app.main import create_app
from app.retriever import search
from app.store import DocumentStore

DOC = """Ahimsa is the highest duty. A monk does not harm any living being.

Satya means truthful speech. One should speak only what is true and beneficial.

Aparigraha is non-possession. One should limit wants to what is needed."""


class FakeGenerator:
    """Records what it was asked and returns a canned answer."""

    def __init__(self, reply: str = "Ahimsa is the highest duty [1]."):
        self.reply = reply
        self.calls: list[tuple[str, list[str]]] = []

    def answer(self, question, passages):
        self.calls.append((question, passages))
        return self.reply


def make_client(generator=None, tmp_path=None):
    store = DocumentStore(None)
    gen = generator or FakeGenerator()
    return TestClient(create_app(store=store, generator=gen)), gen


def test_chunker_keeps_short_text_in_one_chunk():
    assert chunk_text("short text") == ["short text"]


def test_chunker_splits_long_text_under_limit():
    chunks = chunk_text(("word " * 50 + "\n\n") * 10, max_chars=200)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_search_finds_matching_chunk_first():
    chunks = [
        {"chunk_id": "a", "doc_id": "d", "doc_name": "n", "text": "ahimsa non violence"},
        {"chunk_id": "b", "doc_id": "d", "doc_name": "n", "text": "satya truthful speech"},
    ]
    hits = search("What is ahimsa?", chunks)
    assert [h.chunk_id for h in hits] == ["a"]


def test_search_returns_nothing_for_unrelated_question():
    chunks = [{"chunk_id": "a", "doc_id": "d", "doc_name": "n", "text": "ahimsa non violence"}]
    assert search("quantum chromodynamics", chunks) == []


def test_ask_without_matching_docs_says_i_dont_know_and_skips_llm():
    client, gen = make_client()
    client.post("/documents", files={"file": ("doc.txt", DOC.encode(), "text/plain")})

    body = client.post("/ask", json={"question": "quantum chromodynamics"}).json()

    assert body == {"answer": NO_ANSWER, "grounded": False, "sources": []}
    assert gen.calls == []  # the LLM was never called


def test_ask_returns_answer_with_sources():
    client, gen = make_client()
    client.post("/documents", files={"file": ("doc.txt", DOC.encode(), "text/plain")})

    body = client.post("/ask", json={"question": "What is ahimsa?"}).json()

    assert body["grounded"] is True
    assert body["sources"][0]["doc_name"] == "doc.txt"
    assert "Ahimsa" in body["sources"][0]["text"]
    assert len(gen.calls) == 1


def test_model_reply_of_no_answer_is_not_grounded():
    client, _ = make_client(FakeGenerator(reply=NO_ANSWER))
    client.post("/documents", files={"file": ("doc.txt", DOC.encode(), "text/plain")})

    body = client.post("/ask", json={"question": "What is ahimsa?"}).json()

    assert body["answer"] == NO_ANSWER
    assert body["grounded"] is False
    assert body["sources"] == []


def test_json_text_upload_then_ask():
    client, gen = make_client()
    r = client.post("/documents/text", json={"name": "notes", "text": DOC})
    assert r.status_code == 201
    assert client.post("/ask", json={"question": "What is satya?"}).json()["grounded"] is True


def test_json_text_upload_rejects_blank_text():
    client, _ = make_client()
    r = client.post("/documents/text", json={"name": "notes", "text": "   "})
    assert r.status_code == 400


def test_docs_ui_is_off_by_default(monkeypatch):
    monkeypatch.delenv("SWADHYAY_DOCS", raising=False)
    client, _ = make_client()
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 200


def make_pdf(text: str) -> bytes:
    """Build a minimal one-page PDF whose only content is the given text."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = "%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    return out.encode("latin-1")


def test_pdf_upload_then_ask():
    client, _ = make_client()
    pdf = make_pdf("Satya means truthful speech")
    r = client.post("/documents", files={"file": ("satya.pdf", pdf, "application/pdf")})
    assert r.status_code == 201
    body = client.post("/ask", json={"question": "What is satya?"}).json()
    assert body["grounded"] is True
    assert "truthful" in body["sources"][0]["text"]


def test_pdf_with_no_text_is_rejected():
    client, _ = make_client()
    pdf = make_pdf("")  # a page with an empty text stream
    r = client.post("/documents", files={"file": ("blank.pdf", pdf, "application/pdf")})
    assert r.status_code == 400


def test_corrupt_pdf_is_rejected():
    client, _ = make_client()
    r = client.post("/documents", files={"file": ("bad.pdf", b"not really a pdf", "application/pdf")})
    assert r.status_code == 400


def test_upload_rejects_unsupported_type():
    client, _ = make_client()
    r = client.post("/documents", files={"file": ("doc.docx", b"PK", "application/octet-stream")})
    assert r.status_code == 400


def test_list_and_delete_document():
    client, _ = make_client()
    doc = client.post("/documents", files={"file": ("doc.md", DOC.encode(), "text/markdown")}).json()

    assert client.get("/documents").json()[0]["doc_id"] == doc["doc_id"]
    assert client.delete(f"/documents/{doc['doc_id']}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{doc['doc_id']}").status_code == 404


def test_prompt_contains_only_numbered_passages():
    msg = build_user_message("Q?", ["first", "second"])
    assert "[1] first" in msg and "[2] second" in msg and "Question: Q?" in msg


def test_tokenizer_keeps_hindi_words_whole():
    from app.retriever import tokenize

    assert tokenize("दर्शन स्तुति") == ["दर्शन", "स्तुति"]


def test_search_finds_hindi_passage():
    chunks = [
        {"chunk_id": "a", "doc_id": "d", "doc_name": "n", "text": "पाठ-1 दर्शन स्तुति प्रभु पतित पावन"},
        {"chunk_id": "b", "doc_id": "d", "doc_name": "n", "text": "णमोकार महामंत्र पंच परमेष्ठी"},
    ]
    hits = search("दर्शन स्तुति किसकी है", chunks)
    assert [h.chunk_id for h in hits] == ["a"]
