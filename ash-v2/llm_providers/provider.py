"""One LLM call seam over LiteLLM.

The backend is selected by the ``model`` string prefix; one class serves
both our backends, so switching is a config value, not a code change:

- ``ollama/<tag>`` (e.g. ``ollama/qwen2.5:0.5b``) -> local ollama daemon.
- ``openai/<id>`` + ``api_base`` (e.g. ``openai/Qwen/Qwen2.5-7B-Instruct``)
  -> a vLLM OpenAI-compatible server (``vllm serve``). vLLM ignores the
  key, but LiteLLM's OpenAI route requires one — the default dummy covers it.

``schema`` (a JSON Schema dict) constrains the reply to valid JSON on both
backends (vLLM guided decoding / ollama format); ``schema=None`` = free text.
"""
from __future__ import annotations

import time

import litellm

from ash.logger import get_logger

log = get_logger(__name__)


class LiteLLMProvider:
    """Bound model + endpoint; ``chat`` is the only call."""

    def __init__(self, model: str, api_base: str | None = None,
                 api_key: str | None = None, timeout: int = 120):
        self.model = model
        self.api_base = api_base
        self.timeout = timeout
        self.api_key = api_key or "sk-local"  # vLLM ignores it; LiteLLM requires one

    def chat(self, messages: list[dict], temperature: float = 0.6,
             schema: dict | None = None) -> str:
        """One completion; returns the assistant text (``schema`` -> JSON text)."""
        kwargs: dict = {"temperature": temperature}
        if schema is not None:
            # Strict guided decoding on both backends: vLLM enforces the
            # JSON schema natively (xgrammar); LiteLLM maps the same
            # payload onto ollama's structured-output format flag. Only
            # schema-conforming tokens can be emitted — e.g. an enum field
            # can never come back with any other keyword.
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": schema, "strict": True},
            }
        log.debug("chat model=%s messages=%r", self.model, messages)
        start = time.monotonic()
        response = litellm.completion(
            model=self.model, messages=messages, api_base=self.api_base,
            api_key=self.api_key, timeout=self.timeout, **kwargs)
        text = response.choices[0].message.content or ""
        log.info("chat model=%s %.1fs %d chars%s", self.model,
                 time.monotonic() - start, len(text),
                 " (typed)" if schema is not None else "")
        log.debug("reply=%r", text)
        return text
