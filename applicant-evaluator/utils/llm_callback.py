"""
LangChain callback handler that streams LLM token output to the log.

Logs:
  - LLM call start  (model name, prompt char count)
  - Each token      (buffered, flushed every 80 chars or on newline)
  - LLM call end    (total response, elapsed time, approx token count)
  - LLM errors

Usage:
    from utils.llm_callback import LLMLogCallback
    chain.invoke(messages, config={"callbacks": [LLMLogCallback(label="scoring")]})
"""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger("applicant_evaluator.llm")

_FLUSH_EVERY = 120  # chars before flushing a streaming line to the log


class LLMLogCallback(BaseCallbackHandler):
    """Streams LLM tokens and timing info to the applicant_evaluator logger."""

    def __init__(self, label: str = "llm") -> None:
        super().__init__()
        self.label = label
        self._t_start: float = 0.0
        self._buffer: str = ""
        self._full_response: str = ""
        self._token_count: int = 0

    # ── LangChain callback hooks ─────────────────────────────────────────────

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        self._t_start = time.monotonic()
        self._buffer = ""
        self._full_response = ""
        self._token_count = 0
        prompt_chars = sum(len(p) for p in prompts)
        # serialized["name"] is the LangChain class (e.g. "ChatOpenAI"), not the model.
        # The real model id is in invocation_params / serialized kwargs.
        inv = kwargs.get("invocation_params") or {}
        model = (
            inv.get("model")
            or inv.get("model_name")
            or (serialized.get("kwargs") or {}).get("model")
            or serialized.get("name", "unknown")
        )
        logger.debug("[LLM:%s] start  model=%s  prompt=%d chars", self.label, model, prompt_chars)

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        self._buffer += token
        self._full_response += token
        self._token_count += 1
        if len(self._buffer) >= _FLUSH_EVERY or "\n" in self._buffer:
            logger.debug("[LLM:%s] ▸ %s", self.label, self._buffer.replace("\n", "↵"))
            self._buffer = ""

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        if self._buffer:
            logger.debug("[LLM:%s] ▸ %s", self.label, self._buffer.replace("\n", "↵"))
            self._buffer = ""
        elapsed = time.monotonic() - self._t_start

        # Extract token counts from response metadata if available
        total_tokens = self._token_count
        reasoning_tokens = 0
        try:
            # LangChain LLMResult wraps generations; usage is in llm_output or usage_metadata
            gen = response.generations[0][0] if response.generations else None
            if gen and hasattr(gen, "message"):
                usage = getattr(gen.message, "usage_metadata", None) or {}
                if usage:
                    total_tokens = usage.get("output_tokens", self._token_count)
                # Reasoning content shows the model's thinking even with reasoning=True
                reasoning_content = gen.message.additional_kwargs.get("reasoning_content", "")
                if reasoning_content:
                    reasoning_tokens = len(reasoning_content.split())  # rough word count
                    logger.debug(
                        "[LLM:%s] reasoning (~%d words): %.200s…",
                        self.label, reasoning_tokens, reasoning_content,
                    )
        except Exception:
            pass

        preview = self._full_response[:300].replace("\n", " ")
        if len(self._full_response) > 300:
            preview += "…"

        think_note = f" | reasoning ~{reasoning_tokens}w" if reasoning_tokens else ""
        logger.info(
            "[LLM:%s] ✅ done  %.1fs | ~%d tokens%s | response: %s",
            self.label, elapsed, total_tokens, think_note,
            preview if preview else "(empty — check reasoning content)",
        )

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        elapsed = time.monotonic() - self._t_start
        logger.error("[LLM:%s] ❌ error after %.1fs: %s", self.label, elapsed, error)
