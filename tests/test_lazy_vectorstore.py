import importlib
import sys
from types import SimpleNamespace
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
        import langchain.agents as agents

        if not hasattr(agents, "create_agent"):
            monkeypatch.setattr(
                agents, "create_agent", Mock(return_value=Mock()), raising=False
            )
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


def test_retrieve_docs_returns_a_friendly_error_when_the_store_fails(monkeypatch):
    tools = importlib.import_module("src.tools.tools")
    get_vectorstore = Mock(side_effect=RuntimeError("https://private.example"))
    monkeypatch.setattr(tools, "get_vectorstore", get_vectorstore)
    tools._db = None

    result = tools.retrieve_docs.invoke({"query": "a question"})

    assert result == QDRANT_ERROR
    assert "private.example" not in result
