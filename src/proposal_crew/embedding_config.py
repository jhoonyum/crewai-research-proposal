"""
Crew memory embedder selection (CrewAI unified Memory + Chroma embedding functions).

Env:
  PROPOSAL_MEMORY_EMBEDDING — openai | google | sentence-transformer | auto (default)
  OPENAI_EMBEDDING_MODEL     — default text-embedding-3-small
  GEMINI_EMBEDDING_MODEL     — default gemini-embedding-001 (google provider only)
  SENTENCE_TRANSFORMER_MODEL — default all-MiniLM-L6-v2
  ST_DEVICE                  — cpu | cuda (sentence-transformer only)

auto order: OpenAI if OPENAI_API_KEY set; else Google GenAI if GEMINI_API_KEY and
google.generativeai is installed (pip install 'proposal-crew[embed-google]');
else local sentence-transformer (pip install 'proposal-crew[embed-local]').
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any


def _has_google_genai_package() -> bool:
    return importlib.util.find_spec("google.generativeai") is not None


def _openai_spec() -> dict[str, Any]:
    return {
        "provider": "openai",
        "config": {
            "model_name": os.getenv(
                "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
            ),
        },
    }


def _google_spec() -> dict[str, Any]:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Google memory embeddings require GEMINI_API_KEY")
    if not _has_google_genai_package():
        raise ValueError(
            "Google embeddings need: pip install 'proposal-crew[embed-google]' "
            "(or google-generativeai)"
        )
    return {
        "provider": "google-generativeai",
        "config": {
            "api_key": key,
            "model_name": os.getenv(
                "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
            ),
        },
    }


def _ensure_sentence_transformers() -> None:
    if importlib.util.find_spec("sentence_transformers") is None:
        raise ImportError(
            "Local embeddings need sentence-transformers. Install: "
            "pip install 'proposal-crew[embed-local]'"
        )


def _sentence_transformer_spec() -> dict[str, Any]:
    _ensure_sentence_transformers()
    return {
        "provider": "sentence-transformer",
        "config": {
            "model_name": os.getenv(
                "SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2"
            ),
            "device": os.getenv("ST_DEVICE", "cpu"),
        },
    }


def crew_embedder_spec() -> dict[str, Any]:
    """Dict passed to Crew(..., embedder=...) — matches CrewAI EmbedderConfig."""
    mode = (os.getenv("PROPOSAL_MEMORY_EMBEDDING", "auto") or "auto").strip().lower()

    if mode == "openai":
        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise ValueError(
                "PROPOSAL_MEMORY_EMBEDDING=openai requires OPENAI_API_KEY"
            )
        return _openai_spec()

    if mode in ("google", "gemini", "google-generativeai"):
        return _google_spec()

    if mode in ("sentence-transformer", "local", "huggingface", "hf"):
        return _sentence_transformer_spec()

    # auto
    if os.getenv("OPENAI_API_KEY", "").strip():
        return _openai_spec()
    if os.getenv("GEMINI_API_KEY", "").strip() and _has_google_genai_package():
        return _google_spec()
    try:
        return _sentence_transformer_spec()
    except ImportError as exc:
        raise ImportError(
            "No embedding backend available: set OPENAI_API_KEY, or install "
            "'proposal-crew[embed-google]' with GEMINI_API_KEY, or "
            "'proposal-crew[embed-local]' for offline CPU embeddings."
        ) from exc
