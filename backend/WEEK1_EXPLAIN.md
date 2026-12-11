# Backend development and explanation generation

The complete backend runs from `app.main:app`. It extracts and indexes a PDF,
searches its chunks, and generates an explanation from uploaded or supplied text.
Use synthetic reports and run the API on loopback while developing.

## Start the backend

Use Python 3.12, uv, Docker Compose, and Tesseract with English language data. On
Debian or Ubuntu, the OCR packages are `tesseract-ocr` and `tesseract-ocr-eng`.

From `backend/` on Linux:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
uv pip install --python .venv/bin/python -r requirements.txt
docker compose up -d --wait db
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8011
```

The first upload and search download the configured embedding and reranking
models from Hugging Face. Docker Compose creates the database schema on a new
development volume. For a separately managed Postgres server with pgvector,
apply `db/schema.sql` and configure `DATABASE_URL`.

## Choose the explanation provider

Set these values in `backend/.env` or in the server environment. See
`.env.example` for the available settings.

| Provider | Configuration |
| --- | --- |
| Local (default) | Run Ollama with the configured model. Use `LLM_PROVIDER=local`, `LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1` and `LOCAL_LLM_MODEL=qwen2.5:1.5b` by default. Another local server can be used if it supports Chat Completions with JSON Schema output. Set `LOCAL_LLM_API_KEY` if it expects bearer authentication. |
| OpenAI | Use `LLM_PROVIDER=openai` and set `OPENAI_API_KEY` privately. `OPENAI_MODEL` defaults to `gpt-5.4-mini`. The report text is sent to OpenAI in this mode. |

If you already run Ollama, pull the configured model there. Otherwise, start the
optional Compose service from `backend/`:

```bash
docker compose --profile local-llm up -d ollama
docker compose --profile local-llm exec ollama ollama pull qwen2.5:1.5b
```

If you publish Ollama on another port using `SAGE_OLLAMA_PORT`, update
`LOCAL_LLM_BASE_URL` to match. Restart the backend after changing provider
configuration. An unavailable provider returns an error and the backend keeps
the selected provider.

## Exercise the API

From `backend/`, send the included synthetic text fixture:

```bash
curl --fail-with-body http://127.0.0.1:8011/explain \
  -H 'Content-Type: application/json' \
  --data-binary @tests/fixtures/synthetic_explain.json
```

Expect HTTP 200 with an array of sections and `verification_status: "unverified"`.
Compare the actual wording with the synthetic input, including the value and units
and the missing specimen volume.

| Route | Input and output |
| --- | --- |
| `GET /health` | API process liveness. |
| `POST /upload` | Multipart PDF in field `file`. Returns `document_id` and `filename`. |
| `POST /search` | JSON with `document_id` and `query`. Returns chunks, source offsets, and rerank scores. |
| `POST /explain` | JSON with `text`. Returns an unverified explanation. |
| `POST /documents/{document_id}/explain` | Uses the stored full text for the given document ID. |

The upload limit is 10 MiB, 50 pages, and 120,000 extracted characters.
Explanation accepts up to 12,000 characters. Page offsets refer to the original
stored extracted text. Citation mapping and verification are later work.

## Run the checks

From `backend/`:

```bash
.venv/bin/python -m unittest discover -s tests -v
uv pip check --python .venv/bin/python
```

The normal test suite uses simulated LLM responses to check both providers and
their error handling. To test the full path with real Tesseract, Postgres,
embedding and reranking models, and Ollama, start a separate test database:

```bash
SAGE_DB_PORT=55439 docker compose -p grounded-medical-sage-check up -d --wait db
DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:55439/copilot_db \
  RUN_BACKEND_INTEGRATION=1 .venv/bin/python -m unittest discover -s tests -v
SAGE_DB_PORT=55439 docker compose -p grounded-medical-sage-check down
```

The integration test indexes a two-page synthetic PDF that contains one digital
page and one scanned page. It checks exact offsets, retrieval order, and the
response from the local model. The test stores the synthetic report in the
dedicated database.

For text-only testing, install `requirements-explain.txt` and start
`app.explain_demo:app`. This smaller app serves `POST /explain`.
