"""
config.py - paths and secrets for the whole app. Secrets come ONLY from environment variables
or a local `.env` file (gitignored); nothing secret is ever committed.

    NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE   -> the Milestone 2 knowledge graph
    GROQ_API_KEY                                                -> the LLM layer
    F1_DATA_DIR      (optional) folder with the Kaggle CSVs, default <project>/data/raw
    F1_MODEL_DIR     (optional) folder with the saved M1 model, default <project>/models
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache"
LOG_DIR = PROJECT_ROOT / "logs"


def _load_dotenv() -> None:
    """Minimal .env reader (KEY=VALUE lines) so python-dotenv is not required."""
    env = PROJECT_ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def data_dir() -> Path:
    return Path(os.environ.get("F1_DATA_DIR", PROJECT_ROOT / "data" / "raw"))


def model_dir() -> Path:
    return Path(os.environ.get("F1_MODEL_DIR", PROJECT_ROOT / "models"))


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, default)
    return value if value not in ("", None) else default
