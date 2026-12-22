"""Model defaults and query-complexity routing logic."""
import os
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-120b"
DEFAULT_CHEAP_MODEL = "openai/gpt-oss-20b"


@dataclass(frozen=True)
class ModelConfig:
    primary: str
    cheap: str


def get_model_config(environ: Mapping[str, str] | None = None) -> ModelConfig:
    """Read model IDs from an environment mapping, falling back to defaults."""
    env = os.environ if environ is None else environ
    return ModelConfig(
        primary=env.get("PRIMARY_MODEL", DEFAULT_PRIMARY_MODEL),
        cheap=env.get("CHEAP_MODEL", DEFAULT_CHEAP_MODEL),
    )


def classify_complexity(query: str) -> str:
    """Route longer queries to the primary model using a word-count heuristic."""
    return "complex" if len(query.split()) > 40 else "simple"
