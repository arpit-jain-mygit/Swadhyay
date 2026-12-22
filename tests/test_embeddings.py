"""Tests for semantic search. No network: the Gemini call is replaced by fakes."""

import io
import json

from fastapi.testclient import TestClient

from app.embeddings import DIMENSIONS, GeminiEmbedder, dot, normalize
from app.generator import NO_ANSWER
from app.main import create_app
from app.retriever import hybrid_search
from app.store import DocumentStore

# A tiny stand-in for the real model: each dimension is a meaning.
# Dimension 0 = "worship", dimension 1 = "lord", dimension 2 = "food".
CONCEPTS = [
    {"वंदना", "नवाऊँ", "नमस्कार", "पूजा"},
    {"प्रभु", "जिनदेव", "भगवान"},
    {"भोजन", "आहार"},
]


class FakeEmbedder:
    def embed(self, texts, task):
        out = []
        for text in texts:
            words = set(text.replace("।", " ").replace(",", " ").split())
            vector = [1.0 if words & group else 0.0 for group in CONCEPTS]
            out.append(normalize(vector) if any(vector) else [0.0] * len(CONCEPTS))
        return out


def make_client(tmp_path=None, embedder=None):
    store = DocumentStore(embedder=embedder)
    return TestClient(create_app(store=store, generator=FakeGenerator()))


class FakeGenerator:
    def answer(self, question, passages):
        return "Answer from passages [1]."


POEM = "मैं हाथ जोड़ नवाऊँ मस्तक, वीनऊँ तुम चरन जी"
FOOD = "रात्रि भोजन नहीं करेंगे, छना पानी सदा पीयेंगे"


def test_question_matches_by_meaning_without_shared_words():
    # "वंदना" is not in the poem (it says "नवाऊँ"), so keyword search alone misses it.
    store = DocumentStore(embedder=FakeEmbedder())
    store.add("poem", POEM)
    store.add("food", FOOD)
    chunks = store.all_chunks()

    keyword_only = hybrid_search("किसकी वंदना की गई है", chunks, None)
    assert keyword_only == []

    query_vector = FakeEmbedder().embed(["वंदना"], "RETRIEVAL_QUERY")[0]
    hits = hybrid_search("किसकी वंदना की गई है", chunks, query_vector)
    assert hits and hits[0].doc_name == "poem"


def test_unrelated_question_returns_nothing_with_vectors():
    store = DocumentStore(embedder=FakeEmbedder())
    store.add("poem", POEM)
    query_vector = FakeEmbedder().embed(["राजधानी"], "RETRIEVAL_QUERY")[0]
    assert hybrid_search("राजधानी", store.all_chunks(), query_vector) == []


def test_weak_similarity_is_ignored():
    chunks = [{"chunk_id": "a", "doc_id": "d", "doc_name": "n", "text": "x", "vector": [0.5, 0.5, 0.0]}]
    query = normalize([1.0, 0.0, 0.0])  # similarity 0.707 with the chunk: below a 0.8 threshold
    assert hybrid_search("zzz", chunks, query, min_similarity=0.8) == []
    assert hybrid_search("zzz", chunks, query, min_similarity=0.5)


def test_reindex_adds_vectors_to_old_chunks():
    store = DocumentStore()  # saved before embeddings were on
    store.add("poem", POEM)
    assert "vector" not in store.all_chunks()[0]

    store._embedder = FakeEmbedder()
    assert store.reindex() == 1
    assert "vector" in store.all_chunks()[0]


def test_ask_uses_meaning_match_through_api():
    client = make_client(embedder=FakeEmbedder())
    client.post("/documents/text", json={"name": "poem", "text": POEM})
    reply = client.post("/ask", json={"question": "किसकी वंदना की गई है?"}).json()
    assert reply["grounded"] is True
    assert reply["sources"][0]["doc_name"] == "poem"


def test_ask_without_any_match_says_i_dont_know():
    client = make_client(embedder=FakeEmbedder())
    client.post("/documents/text", json={"name": "poem", "text": POEM})
    reply = client.post("/ask", json={"question": "राजधानी कौन सी है?"}).json()
    assert reply["answer"] == NO_ANSWER


class FakeHttpResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_gemini_request_uses_header_key_and_task_type():
    seen = {}

    def opener(request, timeout):
        seen["url"] = request.full_url
        seen["headers"] = dict(request.header_items())
        seen["body"] = json.loads(request.data.decode("utf-8"))
        values = [[3.0, 4.0] + [0.0] * (DIMENSIONS - 2)]
        return FakeHttpResponse(json.dumps({"embeddings": [{"values": values[0]}]}).encode())

    embedder = GeminiEmbedder("secret-key", opener=opener)
    vectors = embedder.embed(["प्रभु"], task="RETRIEVAL_DOCUMENT")

    assert "secret-key" not in seen["url"]  # key is not in the URL
    assert seen["headers"]["X-goog-api-key"] == "secret-key"
    req = seen["body"]["requests"][0]
    assert req["taskType"] == "RETRIEVAL_DOCUMENT"
    assert req["outputDimensionality"] == DIMENSIONS
    assert req["model"] == "models/gemini-embedding-001"
    assert abs(dot(vectors[0], vectors[0]) - 1.0) < 1e-3  # normalized to unit length


def test_gemini_splits_large_input_into_batches_of_100():
    calls = []

    def opener(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        calls.append(len(body["requests"]))
        values = [{"values": [1.0] + [0.0] * (DIMENSIONS - 1)} for _ in body["requests"]]
        return FakeHttpResponse(json.dumps({"embeddings": values}).encode())

    GeminiEmbedder("k", opener=opener).embed(["t"] * 250, task="RETRIEVAL_DOCUMENT")
    assert calls == [100, 100, 50]


def test_rate_limit_is_retried_after_waiting():
    import urllib.error

    waits = []
    calls = {"n": 0}

    def opener(request, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many", {}, io.BytesIO(b"quota"))
        values = [{"values": [1.0] + [0.0] * (DIMENSIONS - 1)}]
        return FakeHttpResponse(json.dumps({"embeddings": values}).encode())

    vectors = GeminiEmbedder("k", opener=opener, sleep=waits.append).embed(["t"], task="RETRIEVAL_QUERY")
    assert len(vectors) == 1
    assert waits == [20]
