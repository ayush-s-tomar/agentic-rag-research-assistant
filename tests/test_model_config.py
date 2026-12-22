from src.model_config import classify_complexity, get_model_config


def test_short_factual_question_uses_simple_route():
    assert classify_complexity("What is the capital of France?") == "simple"


def test_long_question_uses_complex_route():
    query = " ".join(["Explain"] + ["this topic"] * 20)
    assert classify_complexity(query) == "complex"


def test_model_config_uses_groq_defaults():
    config = get_model_config({})

    assert config.primary == "openai/gpt-oss-120b"
    assert config.cheap == "openai/gpt-oss-20b"


def test_model_config_reads_environment_overrides():
    config = get_model_config(
        {"PRIMARY_MODEL": "custom/primary", "CHEAP_MODEL": "custom/cheap"}
    )

    assert config.primary == "custom/primary"
    assert config.cheap == "custom/cheap"
