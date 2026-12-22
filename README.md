# Swadhyay

Swadhyay is a document-only question answering service. You ingest `.txt`, `.md` or `.pdf` files, then ask questions. Answers come only from the ingested documents. If the documents do not contain the answer, the service replies `I don't know.`

Any UI can call it over HTTP.

## How it works

1. **Ingest:** the file is split into chunks of about 800 characters, at paragraph boundaries.
2. **Retrieve:** the question is matched against chunks using BM25 keyword scoring. If no chunk shares a meaningful word with the question, the service returns `I don't know.` and the LLM is never called.
3. **Generate:** the top matching passages go to Claude with a strict system prompt. The model may use only those passages, must cite them as `[1]`, `[2]`, and must reply `I don't know.` if they do not answer the question.
4. **Respond:** the answer, a `grounded` flag, and the source passages are returned.

## Setup

```bash
cd grounded-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key-here
uvicorn app.main:app --reload
```

The service is API-only. There is no web page. To view the interactive API docs during development, set `SWADHYAY_DOCS=1` before starting, then open http://127.0.0.1:8000/docs.

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | (required for `/ask`) | Claude API key |
| `RAG_MODEL` | `claude-sonnet-5-6` | Claude model used for answers |
| `GEMINI_API_KEY` | (optional) | Turns on semantic search with Google's `gemini-embedding-001`. Without it, search is keyword-only |
| `RAG_MIN_SIMILARITY` | `0.6` | Passages less similar than this to the question are ignored. Tune with live tests |
| `RAG_STORE_PATH` | `data/store.json` | Where ingested documents are saved |

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload a `.txt`, `.md` or `.pdf` file (multipart field `file`) |
| POST | `/documents/text` | Ingest text as JSON: `{"name": "...", "text": "..."}` |
| GET | `/documents` | List ingested documents |
| DELETE | `/documents/{doc_id}` | Remove a document |
| POST | `/documents/reindex` | Add meaning-vectors to documents saved before semantic search was turned on |
| POST | `/ask` | Ask a question: `{"question": "...", "top_k": 4}` |
| GET | `/health` | Health check |

Example:

```bash
curl -F "file=@ahimsa.md" http://127.0.0.1:8000/documents
curl -H "Content-Type: application/json" \
  -d '{"name": "ahimsa", "text": "Ahimsa is the highest duty."}' \
  http://127.0.0.1:8000/documents/text
curl -H "Content-Type: application/json" \
  -d '{"question": "What is ahimsa?"}' \
  http://127.0.0.1:8000/ask
```

Sample `/ask` response:

```json
{
  "answer": "Ahimsa is the highest duty [1].",
  "grounded": true,
  "sources": [
    {"doc_id": "...", "doc_name": "ahimsa.md", "chunk_id": "...:0", "text": "...", "score": 2.31}
  ]
}
```

## Running the tests

The tests use a fake LLM and make no API calls.

```bash
.venv/bin/python -m pytest -q
```

## Known limits

- **Keyword matching, not meaning.** A question that uses different words from the document ("harmlessness" for "ahimsa") may get `I don't know.` Adding embeddings later would fix this, at the cost of an embedding provider.
- **PDF text only.** Text is read from the PDF's text layer. Scanned PDFs (images with no text) are rejected, and encrypted PDFs are not supported.
- **Small corpora.** Every question scores all chunks in memory. This is fine for a few thousand chunks.

## Plugging into a UI

Call `POST /ask` from any front end. Show `answer`, and show `sources` when `grounded` is true. Set the API base URL in the UI's configuration.
