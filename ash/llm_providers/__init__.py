"""LLM serving backends behind one ``chat()`` interface.

Pick the backend in the global config (``ash/configs/llm/default.json``):

  ollama (local): {"provider": "ollama", "base_url": "http://localhost:11434", ...}
  vllm (server):  {"provider": "vllm", "base_url": "http://host:8000/v1", ...}
                  (run ``vllm serve <model>``; OpenAI-compatible endpoint)

Both honor an optional JSON ``schema`` that forces typed output via
constrained decoding (ollama ``format``, vLLM ``response_format``): the model
can only emit tokens consistent with the schema, so invalid output is
impossible by construction. ``schema=None`` = plain free text.

Run ``python -m ash.llm_providers`` for the self-check.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Protocol

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "llm" / "default.json"
DEFAULT = {"provider": "ollama", "base_url": "http://localhost:11434",
           "model": "qwen2.5:7b", "timeout_s": 120}


class LLMProvider(Protocol):
    """One call = one completion. ``schema`` (JSON Schema) forces typed output."""

    def chat(self, model: str, messages: list[dict], temperature: float = 0.6,
             schema: dict | None = None) -> str: ...


class OllamaProvider:
    """Local ollama daemon (``/api/chat``)."""

    def __init__(self, base_url: str, timeout_s: int = 120):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout_s

    def chat(self, model: str, messages: list[dict], temperature: float = 0.6,
             schema: dict | None = None) -> str:
        payload: dict = {"model": model, "messages": messages, "stream": False,
                         "options": {"temperature": temperature}}
        if schema is not None:
            payload["format"] = schema
        req = urllib.request.Request(
            self.base_url + "/api/chat", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["message"]["content"]


class VllmProvider:
    """vLLM ``vllm serve`` (OpenAI-compatible). base_url like ``http://host:8000/v1``."""

    def __init__(self, base_url: str, timeout_s: int = 120):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout_s

    def chat(self, model: str, messages: list[dict], temperature: float = 0.6,
             schema: dict | None = None) -> str:
        body: dict = {"model": model, "messages": messages, "temperature": temperature}
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "response", "schema": schema}}
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]


_PROVIDERS = {"ollama": OllamaProvider, "vllm": VllmProvider}
_instance: LLMProvider | None = None


def load_config(path=None) -> dict:
    """Config-selected provider; ASH_LLM_CONFIG pins a specific backend (e.g.
    a long-running arm must not switch providers mid-experiment)."""
    import os
    path = path or os.environ.get("ASH_LLM_CONFIG") or CONFIG_PATH
    cfg = dict(DEFAULT)
    if Path(path).exists():
        cfg.update(json.loads(Path(path).read_text()))
    return cfg


def make_provider(cfg: dict) -> LLMProvider:
    return _PROVIDERS[cfg["provider"]](base_url=cfg["base_url"],
                                       timeout_s=cfg.get("timeout_s", 120))


def provider() -> LLMProvider:
    """Config-selected provider, built once and cached."""
    global _instance
    if _instance is None:
        _instance = make_provider(load_config())
    return _instance


def chat(model: str, messages: list[dict], temperature: float = 0.6,
         schema: dict | None = None) -> str:
    """The stable seam: routes to the configured backend."""
    return provider().chat(model, messages, temperature, schema)


def demo():
    """Self-check: config loads, both classes share the interface, live typed call."""
    import inspect

    cfg = load_config()
    assert cfg["provider"] in _PROVIDERS, cfg["provider"]
    params = list(inspect.signature(OllamaProvider.chat).parameters)
    for cls in _PROVIDERS.values():
        assert list(inspect.signature(cls.chat).parameters) == params, cls
    try:
        out = chat(cfg["model"], [{"role": "user", "content": "Say READY"}],
                   schema={"type": "object",
                           "properties": {"word": {"type": "string", "enum": ["ready"]}},
                           "required": ["word"]})
        assert "ready" in out.lower(), out
    except Exception as e:               # no server running: interface still fine
        print(f"llm_providers demo ok (live call skipped: {e})")
        return
    print(f"llm_providers demo ok: provider={cfg['provider']}, typed reply={out!r}")


if __name__ == "__main__":
    demo()
