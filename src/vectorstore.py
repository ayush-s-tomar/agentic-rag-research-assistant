"""
Shared Qdrant vector store. It uses a persistent local database by default;
set QDRANT_URL and QDRANT_API_KEY to opt into Qdrant Cloud.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

if TYPE_CHECKING:
    from src.hf_embeddings import HFInferenceEmbeddings

load_dotenv()

logger = logging.getLogger(__name__)
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "nimbus_docs")
QDRANT_LOCAL_PATH = Path(
    os.getenv(
        "QDRANT_LOCAL_PATH",
        str(Path(__file__).resolve().parents[1] / ".qdrant_local"),
    )
)
QDRANT_UNAVAILABLE_MESSAGE = (
    "The document database is unavailable right now. Please try again later."
)
SAMPLE_HANDBOOK_PATH = Path(__file__).resolve().parents[1] / "docs" / "demo_handbook.md"
# BAAI/bge-small-en-v1.5 (the model used in HFInferenceEmbeddings) outputs
# 384-dimensional vectors. If you ever change the embedding model, this
# must be updated to match, or collection creation will silently produce
# a store with the wrong vector size.
EMBEDDING_DIM = 384

# Qdrant Cloud free-tier clusters can idle-suspend and take a while to wake,
# similar to Render's old free-tier spin-down. Without an explicit timeout,
# QdrantClient's underlying HTTP calls can hang indefinitely on a suspended
# or unreachable cluster - which looks like a frozen app with nothing in
# the logs. 15s is enough for a normal request; failing loud beats hanging.
QDRANT_TIMEOUT = 15

_embeddings: HFInferenceEmbeddings | None = None
_client: QdrantClient | None = None
_vectorstore: QdrantVectorStore | None = None


class VectorStoreUnavailableError(RuntimeError):
    """Raised when the document vector store cannot be initialized."""


def _get_embeddings() -> HFInferenceEmbeddings:
    global _embeddings
    if _embeddings is None:
        try:
            from hf_embeddings import HFInferenceEmbeddings
        except ImportError:
            from src.hf_embeddings import HFInferenceEmbeddings
        _embeddings = HFInferenceEmbeddings()
    return _embeddings


def _get_client() -> QdrantClient:
    global _client
    if _client is not None:
        return _client

    url = os.getenv("QDRANT_URL")
    if not url:
        QDRANT_LOCAL_PATH.mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=str(QDRANT_LOCAL_PATH))
        return _client

    api_key = os.getenv("QDRANT_API_KEY")
    if not api_key:
        raise VectorStoreUnavailableError(
            "QDRANT_API_KEY must be set when QDRANT_URL is configured."
        )
    try:
        _client = QdrantClient(url=url, api_key=api_key, timeout=QDRANT_TIMEOUT)
        # Force an actual network call now (client construction alone is lazy
        # and won't surface a bad URL/host until first use) so a dead cluster
        # fails here, clearly, instead of hanging on the first real query.
        _client.get_collections()
    except Exception as e:
        _client = None
        raise VectorStoreUnavailableError(
            f"Could not connect to the document database within {QDRANT_TIMEOUT}s."
        ) from e
    return _client


def _ensure_collection(client: QdrantClient) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


def _seed_sample_handbook(
    client: QdrantClient, vectorstore: QdrantVectorStore
) -> None:
    if client.count(collection_name=COLLECTION_NAME, exact=True).count:
        return

    handbook = SAMPLE_HANDBOOK_PATH.read_text(encoding="utf-8")
    paragraphs = [part.strip() for part in handbook.split("\n\n") if part.strip()]
    chunks = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > 800:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}".strip()
    if current:
        chunks.append(current)
    if not chunks:
        raise ValueError(f"Sample handbook is empty: {SAMPLE_HANDBOOK_PATH}")

    vectorstore.add_texts(
        texts=chunks,
        metadatas=[{"source": "Demo handbook"} for _ in chunks],
    )


def get_vectorstore() -> QdrantVectorStore:
    """Return the cached local/cloud store, seeding the handbook when empty."""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    try:
        client = _get_client()
        _ensure_collection(client)
        _vectorstore = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=_get_embeddings(),
        )
        _seed_sample_handbook(client, _vectorstore)
    except VectorStoreUnavailableError:
        raise
    except Exception as e:
        _vectorstore = None
        logger.exception("Could not initialize the document database")
        raise VectorStoreUnavailableError(
            "Could not initialize the document database."
        ) from e
    return _vectorstore