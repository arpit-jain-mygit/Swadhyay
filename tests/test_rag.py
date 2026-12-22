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


def test_upload_rejects_unsupported_type():
    client, _ = make_client()
    r = client.post("/documents", files={"file": ("doc.pdf", b"%PDF", "application/pdf")})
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
