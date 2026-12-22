# Agentic RAG Research Assistant

A document-grounded research assistant that combines retrieval-augmented
generation, complexity-based model routing, and a separate resume-screening
tool.

**Live demo:** https://agentic-rag-groq.streamlit.app

![CI](https://github.com/ayush-s-tomar/agentic-rag-research-assistant/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![Streamlit](https://img.shields.io/badge/frontend-Streamlit-FF4B4B.svg)

## Demo

![Agentic RAG Research Assistant](./assets/agentic_rag_banner.png)

![Grounded answer and refusal demo](./assets/demo.gif)

The demo shows a grounded answer with a source citation and an honest refusal
when the uploaded documents do not contain the answer.

## TL;DR

- Answers document-specific questions from retrieved content instead of
  guessing.
- Routes simple questions to a cheaper model and longer questions to the
  primary model.
- Embeddings run locally with `sentence-transformers`; no Hugging Face API
  token is required.
- The evaluation set is placeholder data. **No evaluation scores are reported.**

## Architecture

```text
Question
   |
   v
Streamlit app (frontend/app.py)
   |
   v
Agent (src/agent.py) -- Groq primary model
   |-- retrieve_docs --> local Qdrant (or optional Qdrant Cloud)
   |                      ^
   |                      |
   |                local sentence-transformers embeddings
   |-- route_query --> cheap or primary model, selected by query length
   `-- screen_resume --> optional separate service
```

The optional FastAPI app in `src/api.py` exposes the same agent over HTTP.

## Tech stack

| Layer | Technology |
|---|---|
| Inference | Groq, configured by `PRIMARY_MODEL` and `CHEAP_MODEL` |
| Agent | LangChain agent with LangGraph |
| Vector store | Local persistent Qdrant; optional Qdrant Cloud |
| Embeddings | Local `sentence-transformers`, `BAAI/bge-small-en-v1.5` |
| Frontend | Streamlit Community Cloud |
| Optional API | FastAPI |

Model defaults are `openai/gpt-oss-120b` (primary) and
`openai/gpt-oss-20b` (cheap). Set either environment variable to use a
different Groq-compatible model. The agent allows up to 8,192 generated
tokens to leave room for reasoning and short answers.

## Quickstart

The demo requires only `GROQ_API_KEY` (and Python 3.11 to run locally). It uses
a local persistent Qdrant database and automatically loads its bundled sample
handbook, so no Qdrant account or document upload is required.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Set `GROQ_API_KEY` in `.env`. On first startup, the public
`BAAI/bge-small-en-v1.5` embedding model downloads anonymously (about 130 MB)
and is cached locally; no Hugging Face login or token is needed. Optional
`QDRANT_URL` and `QDRANT_API_KEY` settings switch to Qdrant Cloud. Without a
cloud URL, the database persists in `.qdrant_local/` (or `QDRANT_LOCAL_PATH`).

The bundled Cedar Grove sample handbook is indexed automatically if the local
database is empty. You can also add PDFs under `data\raw\` and ingest them:

```powershell
python src\ingest.py
streamlit run frontend\app.py
```

The Streamlit app also supports uploading PDFs directly. For local retrieval
or agent checks, run `python src\retrieve_test.py "your question"` or
`python src\agent.py "your question"`.

See [docs/DESIGN.md](docs/DESIGN.md) for design rationale, project phases,
and deployment notes.

## Known limitations

- Query complexity is estimated with a word-count heuristic and may misroute
  short but difficult questions.
- Groq tool calls can occasionally be malformed on ambiguous questions.
- Resume screening requires a separate service and is not part of the default
  demo flow.
- The evaluation set is placeholder data; no scores are available or reported.

## Roadmap

- [x] Move both routed model IDs into environment-backed configuration and
  migrate to current Groq models.
- [ ] Replace the placeholder eval data with a real 30–50 question set.
- [ ] Evaluate a trained complexity classifier against the current heuristic.
- [ ] Improve handling of malformed tool calls.
- [ ] Add persistent local fallback support for the standalone API.

## License

Distributed under the MIT License. See [LICENSE](LICENSE).
