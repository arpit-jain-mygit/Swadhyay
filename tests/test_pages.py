"""Page numbers and page links. S3 and Textract are fakes, so no AWS calls are made."""

from fastapi.testclient import TestClient

from app.main import create_app
from app.ocr import TextractOcr
from app.store import DocumentStore
from tests.test_rag import FakeGenerator
from tests.test_uploads import FakeUploads

PAGES = [
    "पाठ-1 दर्शन स्तुति। प्रभु पतित पावन मैं अपावन।",
    "",  # a blank page is skipped
    "छवि वीतरागी नग्नमुद्रा, दृष्टि नासा पे धरे।",
]


def test_chunks_keep_their_pdf_page_number_and_skip_blank_pages():
    store = DocumentStore()
    store.add_pages("book.pdf", PAGES)
    pages = sorted({c["page"] for c in store.all_chunks()})
    assert pages == [1, 3]


def test_plain_text_has_no_page_number():
    store = DocumentStore()
    store.add("notes.txt", "Ahimsa is the highest duty.")
    assert store.all_chunks()[0]["page"] is None


def test_answer_cites_page_and_links_to_that_page_of_the_pdf():
    uploads = FakeUploads()
    uploads.objects["pdfs/doc.pdf"] = b"%PDF"  # the kept copy is looked up by its doc id below
    client = TestClient(
        create_app(store=DocumentStore(), generator=FakeGenerator(), upload_storage=uploads)
    )
    store = client.app.state.store
    result = store.add_pages("book.pdf", PAGES)
    store.set_pdf_key(result["doc_id"], f"pdfs/{result['doc_id']}.pdf")

    reply = client.post("/ask", json={"question": "छवि वीतरागी नग्नमुद्रा?"}).json()

    source = reply["sources"][0]
    assert source["page"] == 3
    assert source["pdf_url"].startswith(f"https://bucket.example.com/pdfs/{result['doc_id']}.pdf")
    assert source["pdf_url"].endswith("#page=3")


def test_plain_text_source_has_no_page_link():
    client = TestClient(
        create_app(store=DocumentStore(), generator=FakeGenerator(), upload_storage=FakeUploads())
    )
    client.post("/documents/text", json={"name": "notes", "text": "Ahimsa is the highest duty."})
    source = client.post("/ask", json={"question": "ahimsa"}).json()["sources"][0]
    assert source["page"] is None
    assert source["pdf_url"] is None


def test_deleting_a_pdf_document_removes_its_kept_copy():
    uploads = FakeUploads()
    client = TestClient(
        create_app(store=DocumentStore(), generator=FakeGenerator(), upload_storage=uploads)
    )
    store = client.app.state.store
    result = store.add_pages("book.pdf", PAGES)
    key = f"pdfs/{result['doc_id']}.pdf"
    store.set_pdf_key(result["doc_id"], key)
    uploads.objects[key] = b"%PDF"

    assert client.delete(f"/documents/{result['doc_id']}").status_code == 204
    assert key not in uploads.objects


class FakeTextractClient:
    """Two pages of LINE blocks, returned in one response."""

    def __init__(self):
        self.calls = 0

    def get_document_text_detection(self, JobId, NextToken=None):
        self.calls += 1
        return {
            "JobStatus": "SUCCEEDED",
            "Blocks": [
                {"BlockType": "LINE", "Page": 1, "Text": "पहला पेज"},
                {"BlockType": "LINE", "Page": 2, "Text": "दूसरा पेज"},
                {"BlockType": "LINE", "Page": 2, "Text": "दूसरी पंक्ति"},
                {"BlockType": "WORD", "Page": 2, "Text": "ignored"},
            ],
        }


def test_textract_text_is_grouped_by_page():
    status, pages = TextractOcr("bucket", client=FakeTextractClient()).status("job-1")
    assert status == "SUCCEEDED"
    assert pages == ["पहला पेज", "दूसरा पेज\nदूसरी पंक्ति"]


def test_sources_show_only_the_passages_the_answer_cites():
    class CitesSecond:
        def answer(self, question, passages):
            return "Only the second passage answers this [2]."

    client = TestClient(
        create_app(store=DocumentStore(), generator=CitesSecond(), upload_storage=FakeUploads())
    )
    client.post("/documents/text", json={"name": "a", "text": "Ahimsa is the highest duty."})
    client.post("/documents/text", json={"name": "b", "text": "Ahimsa means not hurting any living being."})
    reply = client.post("/ask", json={"question": "ahimsa"}).json()
    assert len(reply["sources"]) == 1
    assert reply["sources"][0]["doc_name"] == "b"


def test_two_page_spreads_report_printed_pages_and_keep_pdf_page_for_link():
    uploads = FakeUploads()
    client = TestClient(create_app(store=DocumentStore(), generator=FakeGenerator(), upload_storage=uploads))
    store = client.app.state.store
    spread_pages = ["cover", "printed one", "printed two and three"]
    result = store.add_pages("book.pdf", spread_pages, pages_per_sheet=2)
    store.set_pdf_key(result["doc_id"], f"pdfs/{result['doc_id']}.pdf")

    chunks = {c["page"]: c for c in store.all_chunks()}
    assert chunks[2]["printed"] == [1]
    assert chunks[3]["printed"] == [2, 3]

    reply = client.post("/ask", json={"question": "printed two"}).json()
    source = next(s for s in reply["sources"] if s["page"] == 3)
    assert source["printed_pages"] == [2, 3]
    assert source["pdf_url"].endswith("#page=3")


def test_hits_from_the_same_page_become_one_source():
    from app.retriever import Passage
    from app.main import _one_passage_per_page

    hits = [
        Passage("d:1", "doc", "b.pdf", "first line", 0.9, 2),
        Passage("d:2", "doc", "b.pdf", "second line", 0.5, 2),
        Passage("d:3", "doc", "b.pdf", "other page", 0.4, 3),
    ]
    merged = _one_passage_per_page(hits)
    assert [m.page for m in merged] == [2, 3]
    assert merged[0].text == "first line\nsecond line"
    assert merged[0].score == 0.9


def test_chunker_keeps_whole_lines_when_a_page_has_no_blank_lines():
    from app.chunker import chunk_text

    page = "\n".join(f"पंक्ति संख्या {i} यहाँ है" for i in range(60))
    chunks = chunk_text(page, max_chars=200)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    for chunk in chunks:
        for line in chunk.split("\n"):
            assert line.startswith("पंक्ति संख्या")
