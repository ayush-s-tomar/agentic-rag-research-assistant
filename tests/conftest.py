"""Lightweight optional dependency stubs for tests that import application modules."""
import importlib.util
import os
import sys
from types import ModuleType, SimpleNamespace

# src.agent and src.tools.tools build their Groq client when imported. Give them a
# placeholder key so importing never needs a real credential; no request is ever sent.
os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")


def _is_installed(package_name: str) -> bool:
    try:
        return importlib.util.find_spec(package_name) is not None
    except (ImportError, ValueError):
        return package_name in sys.modules


def _module(name: str, *, package: bool = False) -> ModuleType:
    module = ModuleType(name)
    if package:
        module.__path__ = []
    sys.modules[name] = module
    return module


if not _is_installed("langchain_qdrant"):
    module = _module("langchain_qdrant")

    class QdrantVectorStore:
        def __init__(self, *args, **kwargs):
            pass

    module.QdrantVectorStore = QdrantVectorStore


if not _is_installed("qdrant_client"):
    qdrant_client = _module("qdrant_client", package=True)
    http = _module("qdrant_client.http", package=True)
    models = _module("qdrant_client.http.models")

    class QdrantClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Qdrant access is disabled in tests.")

    class VectorParams:
        def __init__(self, *args, **kwargs):
            pass

    models.Distance = SimpleNamespace(COSINE="cosine")
    models.VectorParams = VectorParams
    qdrant_client.QdrantClient = QdrantClient
    qdrant_client.http = http
    http.models = models
    sys.modules["qdrant_client.models"] = models


if not _is_installed("langchain_core"):
    langchain_core = _module("langchain_core", package=True)
    tools = _module("langchain_core.tools")
    messages = _module("langchain_core.messages")
    embeddings = _module("langchain_core.embeddings")

    def tool(function=None, **kwargs):
        def decorate(func):
            def invoke(inputs):
                if isinstance(inputs, dict):
                    return func(**inputs)
                return func(inputs)

            func.invoke = invoke
            return func

        return decorate(function) if function is not None else decorate

    class SystemMessage:
        def __init__(self, content):
            self.content = content

    class AIMessageChunk:
        pass

    class Embeddings:
        pass

    tools.tool = tool
    messages.SystemMessage = SystemMessage
    messages.AIMessageChunk = AIMessageChunk
    embeddings.Embeddings = Embeddings
    langchain_core.tools = tools
    langchain_core.messages = messages
    langchain_core.embeddings = embeddings


if not _is_installed("langchain_openai"):
    module = _module("langchain_openai")

    class ChatOpenAI:
        def __init__(self, *args, **kwargs):
            pass

        def invoke(self, *args, **kwargs):
            raise AssertionError("Model requests are disabled in tests.")

    module.ChatOpenAI = ChatOpenAI


if not _is_installed("langchain"):
    langchain = _module("langchain", package=True)
    agents = _module("langchain.agents")

    def create_agent(*args, **kwargs):
        return SimpleNamespace(
            invoke=lambda *a, **k: None,
            stream=lambda *a, **k: iter(()),
        )

    agents.create_agent = create_agent
    langchain.agents = agents


if not _is_installed("langchain_groq"):
    _module("langchain_groq")

if not _is_installed("langchain_community"):
    _module("langchain_community", package=True)


if not _is_installed("openai"):
    module = _module("openai")

    class RateLimitError(Exception):
        pass

    module.RateLimitError = RateLimitError


if not _is_installed("tenacity"):
    module = _module("tenacity")
    module.retry = lambda *a, **k: lambda function: function
    module.retry_if_exception_type = lambda *a, **k: None
    module.stop_after_attempt = lambda *a, **k: None
    module.wait_fixed = lambda *a, **k: None


if not _is_installed("requests"):
    module = _module("requests")

    class RequestException(Exception):
        pass

    module.RequestException = RequestException
    module.post = lambda *a, **k: None


if not _is_installed("dotenv"):
    module = _module("dotenv")
    module.load_dotenv = lambda *a, **k: False


if not _is_installed("sentence_transformers"):
    module = _module("sentence_transformers")

    class SentenceTransformer:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Embedding model downloads are disabled in tests.")

    module.SentenceTransformer = SentenceTransformer
