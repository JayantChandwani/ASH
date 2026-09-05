"""Typed, file-backed settings for ASH.

All knobs live in ``ash/config.json`` so you can change environment, policy,
LLM, and federation settings without editing code. :func:`load_settings` reads
that file (falling back to built-in defaults if it is absent) and returns a
validated :class:`Settings` object.

Format: JSON. Validated with pydantic so a bad/missing field fails loudly
instead of silently breaking later.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


class EnvSettings(BaseModel):
    """HeMAC environment config."""

    area_size: tuple[int, int] = (500, 500)
    max_cycles: int = 200
    n_observers: int = 1
    n_drones: int = 1
    n_provisioners: int = 1
    min_obstacles: int = 0
    max_obstacles: int = 1
    rescuing_targets: bool = True
    seed: int = 0
    drone_max_speed: int = 10
    drone_max_charge: int = 9999
    episode_seconds: float = 300.0  # sim seconds each episode represents


class PolicySettings(BaseModel):
    """Which policy each client runs; 'no_sharing' baselines or 'llm'."""

    kind: Literal["random", "scripted", "llm"] = "llm"


class LLMSettings(BaseModel):
    """Point at any OpenAI-compatible endpoint (local Ollama, OpenAI, etc.)."""

    model: str = "llama3.2:3b"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    temperature: float = 0.0
    max_tokens: int = 32
    system_prompt: str = (
        "You are a robot agent in a warehouse search mission. Use your "
        "observation and any KNOWN FACTS learned by other robots to choose the "
        "best action. Follow the output instructions in the message exactly "
        "and reply with nothing else."
    )


class ExtractionSettings(BaseModel):
    """How clients distil local transitions into triples."""

    kind: Literal["rule", "llm"] = "llm"
    max_triples: int = 10
    max_events: int = 25  # transcript cap: number of eventful transitions shown
    max_tokens: int = 400  # LLM extraction reply budget (kind="llm" only)


class FederationSettings(BaseModel):
    """Federated knowledge-sharing loop."""

    rounds: int = 3
    episodes_per_round: int = 2
    top_k: int = 3
    share_every_round: bool = True
    partial_participation: float = 1.0  # fraction of clients that share each round


class MetricsSettings(BaseModel):
    """What to report each round."""

    fleet_metric: Literal["mean", "sum"] = "mean"
    verbose: bool = True


class Settings(BaseModel):
    """Top-level ASH configuration."""

    env: EnvSettings = Field(default_factory=EnvSettings)
    policy: PolicySettings = Field(default_factory=PolicySettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    extraction: ExtractionSettings = Field(default_factory=ExtractionSettings)
    federation: FederationSettings = Field(default_factory=FederationSettings)
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from a JSON file, defaulting to ``ash/config.json``.

    If the file is missing, returns the built-in defaults.
    """
    if path is None:
        path = CONFIG_PATH
    path = Path(path)
    if not path.exists():
        return Settings()
    with open(path, "r") as fh:
        data = json.load(fh)
    return Settings(**data)
