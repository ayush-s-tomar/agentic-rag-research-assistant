import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

from src import vectorstore

QDRANT_ERROR = "The document database is unavailable right now. Please try again later."


def test_importing_tools_and_agent_does_not_connect(monkeypatch):
    network_access = Mock(side_effect=AssertionError("unexpected network access"))
    monkeypatch.setattr(vectorstore, "_get_client", network_access)
    monkeypatch.setattr(vectorstore, "_get_embeddings", network_access)
    sys.modules.pop("src.tools.tools", None)
    sys.modules.pop("src.agent", None)

    try:
        importlib.import_module("src.tools.tools")
        agents = ModuleType("langchain.agents")
        agents.create_agent = Mock(return_value=Mock())
        monkeypatch.setitem(sys.modules, "langchain.agents", agents)
        importlib.import_module("src.agent")
        network_access.assert_not_called()
    finally:
        sys.modules.pop("src.tools.tools", None)
        sys.modules.pop("src.agent", None)


def test_retrieve_docs_lazily_caches_the_vectorstore(monkeypatch):
    tools = importlib.import_module("src.tools.tools")
    store = Mock()
    store.similarity_search.return_value = [SimpleNamespace(page_content="found text")]
    get_vectorstore = Mock(return_value=store)
    monkeypatch.setattr(tools, "get_vectorstore", get_vectorstore)
    tools._db = None

    first_result = tools.retrieve_docs.invoke({"query": "first query"})
    second_result = tools.retrieve_docs.invoke({"query": "second query"})

    assert first_result == "found text"
    assert second_result == "found text"
    get_vectorstore.assert_called_once_with()


def test_retrieve_docs_returns_a_friendly_error_when_the_store_fails(
    monkeypatch, caplog
):
    tools = importlib.import_module("src.tools.tools")
    get_vectorstore = Mock(side_effect=RuntimeError("https://private.example"))
    monkeypatch.setattr(tools, "get_vectorstore", get_vectorstore)
    tools._db = None

    result = tools.retrieve_docs.invoke({"query": "a question"})

    assert result == QDRANT_ERROR
    assert "private.example" not in result
    assert "https://private.example" in caplog.text


def test_qdrant_uses_local_persistence_without_a_cloud_url(monkeypatch, tmp_path):
    client = Mock()
    constructor = Mock(return_value=client)
    monkeypatch.setattr(vectorstore, "QdrantClient", constructor)
    monkeypatch.setattr(vectorstore, "_client", None)
    monkeypatch.setattr(vectorstore, "QDRANT_LOCAL_PATH", tmp_path / "local-db")
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("QDRANT_API_KEY", "")

    assert vectorstore._get_client() is client
    constructor.assert_called_once_with(path=str(tmp_path / "local-db"))
    assert (tmp_path / "local-db").is_dir()


def test_qdrant_cloud_client_is_used_when_url_is_configured(monkeypatch):
    client = Mock()
    constructor = Mock(return_value=client)
    monkeypatch.setattr(vectorstore, "QdrantClient", constructor)
    monkeypatch.setattr(vectorstore, "_client", None)
    monkeypatch.setenv("QDRANT_URL", "https://qdrant.example")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")

    assert vectorstore._get_client() is client
    constructor.assert_called_once_with(
        url="https://qdrant.example",
        api_key="test-key",
        timeout=vectorstore.QDRANT_TIMEOUT,
    )
    client.get_collections.assert_called_once_with()


def test_first_empty_store_load_seeds_the_bundled_handbook(monkeypatch, tmp_path):
    handbook_path = tmp_path / "handbook.md"
    handbook_path.write_text(
        "# Demo\n\nThe library opens at 9 a.m.\n\nRooms can be booked for two hours.",
        encoding="utf-8",
    )
    client = Mock()
    client.get_collections.return_value.collections = [
        SimpleNamespace(name=vectorstore.COLLECTION_NAME)
    ]
    client.count.return_value.count = 0
    store = Mock()
    monkeypatch.setattr(vectorstore, "SAMPLE_HANDBOOK_PATH", handbook_path)
    monkeypatch.setattr(vectorstore, "_get_client", lambda: client)
    monkeypatch.setattr(vectorstore, "_get_embeddings", lambda: object())
    monkeypatch.setattr(
        vectorstore, "QdrantVectorStore", Mock(return_value=store)
    )
    monkeypatch.setattr(vectorstore, "_vectorstore", None)

    assert vectorstore.get_vectorstore() is store

    store.add_texts.assert_called_once()
    texts = store.add_texts.call_args.kwargs["texts"]
    metadata = store.add_texts.call_args.kwargs["metadatas"]
    assert any("library opens at 9 a.m." in text for text in texts)
    assert all(item == {"source": "Demo handbook"} for item in metadata)


def test_nonempty_store_does_not_add_sample_handbook(monkeypatch):
    client = Mock()
    client.count.return_value.count = 1
    store = Mock()

    vectorstore._seed_sample_handbook(client, store)

    store.add_texts.assert_not_called()
