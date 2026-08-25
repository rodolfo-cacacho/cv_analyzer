"""
LLM backend configuration.

The app talks to a LiteLLM proxy (OpenAI-compatible API) rather than Ollama
directly. Credentials come from environment variables:

  LLM_BASE_URL      e.g. http://litellm:4000  (in-Docker) or http://localhost:4000
  API_LITELLM_KEY   bearer key for the proxy

Load order:
  1. Real environment variables (Docker compose injects them) — preferred.
  2. Fallback: a .env file at the repo root (local dev). python-dotenv tolerates
     the spaces around "=" present in that file.

The base_url passed to ChatOpenAI / the OpenAI client must point at the
OpenAI-compatible root. LiteLLM serves both `/models` and `/v1/...`; the OpenAI
SDK appends `/...` to the base_url, so we normalise to end with `/v1`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger("applicant_evaluator.llm_config")

# utils/ -> applicant-evaluator/ -> cv_evaluation/  (repo root holds .env)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATH = _REPO_ROOT / ".env"

_dotenv_loaded = False


class LLMConfigError(RuntimeError):
    """Raised when the LiteLLM proxy settings are missing."""


def _ensure_dotenv_loaded() -> None:
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    _dotenv_loaded = True
    if _ENV_PATH.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(_ENV_PATH, override=False)
            logger.debug("Loaded .env from %s", _ENV_PATH)
        except Exception as exc:  # pragma: no cover - dotenv optional
            logger.warning("Could not load .env (%s): %s", _ENV_PATH, exc)


def _normalise_base_url(url: str) -> str:
    """Ensure the URL ends with /v1 (OpenAI SDK appends paths to it)."""
    url = url.strip().rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def get_llm_settings() -> tuple[str, str]:
    """
    Return (base_url, api_key) for the LiteLLM proxy.

    Raises LLMConfigError if either value is missing after checking env + .env.
    """
    base_url = os.getenv("LLM_BASE_URL")
    api_key = os.getenv("API_LITELLM_KEY")

    if not base_url or not api_key:
        _ensure_dotenv_loaded()
        base_url = base_url or os.getenv("LLM_BASE_URL")
        api_key = api_key or os.getenv("API_LITELLM_KEY")

    if not base_url or not api_key:
        raise LLMConfigError(
            "Missing LLM proxy settings. Expected LLM_BASE_URL and API_LITELLM_KEY "
            f"as environment variables or in {_ENV_PATH}."
        )

    return _normalise_base_url(base_url), api_key.strip()
