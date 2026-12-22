from unittest.mock import Mock

from src import hf_embeddings


def test_public_embedding_model_loads_without_authentication(monkeypatch):
    model = Mock()
    constructor = Mock(return_value=model)
    monkeypatch.setattr(hf_embeddings, "SentenceTransformer", constructor)

    embeddings = hf_embeddings.HFInferenceEmbeddings()

    constructor.assert_called_once_with("BAAI/bge-small-en-v1.5", token=False)
    assert embeddings._model is model
