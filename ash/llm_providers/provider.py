from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import litellm
from dotenv import load_dotenv
from litellm import ModelResponse

from ash.logger import get_logger

load_dotenv()

log = get_logger(__name__)

LOCAL_API_KEY = "sk-local"


@dataclass
class LLMConfig:
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    api_base: str | None = "http://localhost:8100/v1"
    api_key_env: str | None = None
    timeout: int = 120
    temperature: float = 0.2


class LiteLLMProvider:

    def __init__(self, model: str, api_base: str | None = None,
                 api_key_env: str | None = None, timeout: int = 120,
                 temperature: float = 0.2):
        self.model = model
        self.api_base = api_base
        self.timeout = timeout
        self.temperature = temperature
        self.api_key_env = api_key_env
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise ValueError(f"{api_key_env} is not set; add it to .env")
            self.api_key = key
        else:
            self.api_key = LOCAL_API_KEY

    def chat(self, messages: list[dict], temperature: float | None = None,
             schema: dict | None = None) -> str:
        kwargs: dict = {"temperature": self.temperature if temperature is None else temperature}
        if schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": schema, "strict": True},
            }
        log.debug("chat model=%s messages=%r", self.model, messages)
        start = time.monotonic()
        response = cast(ModelResponse, litellm.completion(
            model=self.model, messages=messages, api_base=self.api_base,
            api_key=self.api_key, timeout=self.timeout, stream=False, **kwargs))
        text = response.choices[0].message.content or ""
        log.info("chat model=%s %.1fs %d chars%s", self.model,
                 time.monotonic() - start, len(text),
                 " (typed)" if schema is not None else "")
        log.debug("reply=%r", text)
        return text


def make_provider(cfg: LLMConfig) -> LiteLLMProvider:
    return LiteLLMProvider(cfg.model, api_base=cfg.api_base,
                           api_key_env=cfg.api_key_env, timeout=cfg.timeout,
                           temperature=cfg.temperature)


@dataclass
class EmbedderConfig:
    model: str = "ollama/nomic-embed-text"
    api_base: str | None = None


def make_embedder(cfg: EmbedderConfig) -> Callable[[list[str]], dict]:
    import torch

    def encode(names: list[str]) -> dict:
        response = litellm.embedding(model=cfg.model, input=names, api_base=cfg.api_base)
        return {name: torch.tensor(item["embedding"])
                for name, item in zip(names, response.data, strict=True)}

    return encode
