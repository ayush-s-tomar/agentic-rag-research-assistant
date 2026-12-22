# Design notes

This document keeps the implementation rationale and project history that are
intentionally omitted from the short [README](../README.md).

## Design decisions

- **Groq for inference:** OpenAI-compatible requests provide fast hosted
  inference. The primary model handles the agent and complex routed questions;
  the cheaper model handles simple routed questions. Both can be changed with
  `PRIMARY_MODEL` and `CHEAP_MODEL`.
- **Strict grounding:** the agent must retrieve relevant document content
  before answering document-specific questions and should refuse when the
  content is insufficient.
- **Qdrant Cloud:** hosted persistence avoids losing the knowledge base when
  an application host restarts. It introduces dependence on the configured
  Qdrant service and its availability.
- **Local embeddings:** `sentence-transformers` downloads
  `BAAI/bge-small-en-v1.5` and generates embeddings locally. The first run
  requires downloading the model; no Hugging Face API token is needed.
- **Heuristic routing:** a word-count threshold keeps short questions on the
  cheaper model and longer questions on the primary model. It is intentionally
  simple and may route short, difficult questions to the smaller model.
- **Separate resume screener:** `screen_resume` expects an optional
  `RESUME_SCREENER_URL` service and is not part of the default live-demo flow.

## Project phases

| Phase | Scope | Main files |
|---|---|---|
| 1 | Ingest and chunk documents | `src/ingest.py` |
| 2 | Embed, store, and retrieve | `src/ingest.py`, `src/retrieve_test.py`, `src/rag_basic.py` |
| 3 | Agent, tools, and model routing | `src/agent.py`, `src/tools/tools.py`, `src/model_config.py` |
| 4 | Evaluation and cost estimates | `src/eval/run_eval.py`, `src/eval/cost_comparison.py` |
| 5 | Streamlit demo and optional API | `frontend/app.py`, `src/api.py` |

The evaluation harness is implemented, but `src/eval/eval_set.jsonl` remains
placeholder data. No evaluation scores are reported.

## Operational notes

- The Streamlit app connects directly to Groq and Qdrant Cloud.
- The standalone FastAPI app is optional and intended for local use.
- Required deployment secrets are `GROQ_API_KEY`, `QDRANT_URL`, and
  `QDRANT_API_KEY`; model IDs are optional environment settings with defaults.
- `src/eval/cost_comparison.py` uses Groq's current per-million-token prices
  and reads `src/eval/request_log.csv` when routed traffic is available.
