from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from ash.agent import AgentConfig
from ash.envs.agentsnet.env import EnvConfig
from ash.envs.alfworld.env import AlfWorldConfig
from ash.envs.webshop.env import WebShopConfig
from ash.extractor import ExtractorConfig
from ash.fl.simulation import SimulationConfig
from ash.global_alignment.server import AlignmentConfig
from ash.llm_providers import EmbedderConfig, LLMConfig
from ash.rag_baseline.server import RAGConfig
from ash.sharing import SharingConfig


@dataclass
class ExperimentConfig:
    arms: list[str] = field(default_factory=lambda: [
        "rag_baseline", "global_alignment:llm", "solo"])
    reference_arm: str = ""
    graph_models: list[str] = field(default_factory=lambda: ["ws", "ba", "dt"])
    graph_sizes: list[int] = field(default_factory=lambda: [8])
    graph_indices: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    games: list[int] = field(default_factory=lambda: [0, 1, 2])
    goals: list[int] = field(default_factory=lambda: [0, 1, 2])
    seeds: list[int] = field(default_factory=lambda: [0])
    out_dir: str = ""
    max_consecutive_errors: int = 3
    bootstrap: int = 2000
    summarize_only: bool = False
    log_trajectory: bool = True
    probe_every: int = 0
    probe_retrieval: str = "question"
    plot: bool = True


@dataclass
class BenchConfig:
    traj_dirs: list[str] = field(default_factory=lambda: ["outputs/check/matching_echo_fix/traj"])
    max_steps: int = 0
    out: str = "outputs/bench"


@dataclass
class Config:
    debug: bool = False
    log_kg: bool = False
    dataset: str = "agentsnet"
    relations: str = "agentsnet"
    plain_relations: bool = False
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    alfworld: AlfWorldConfig = field(default_factory=AlfWorldConfig)
    webshop: WebShopConfig = field(default_factory=WebShopConfig)
    sharing: SharingConfig = field(default_factory=SharingConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    extractor: ExtractorConfig = field(default_factory=ExtractorConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    extractor_llm: LLMConfig = field(default_factory=LLMConfig)
    agent_llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)


CONFIGS = Path(__file__).with_name("configs")


def load_config(dataset: str | None = None, overrides: Sequence[str] = ()) -> Config:
    from hydra import compose, initialize_config_dir
    from hydra.core.config_store import ConfigStore
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    ConfigStore.instance().store(name="base_config", node=Config)
    args = [*overrides, *([f"datasets={dataset}"] if dataset else [])]
    if GlobalHydra.instance().is_initialized():
        raw = compose(config_name="config", overrides=args)
    else:
        with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
            raw = compose(config_name="config", overrides=args)
    return cast(Config, OmegaConf.to_object(raw))


def demo():
    loaded = load_config("alfworld")
    assert loaded.dataset == "alfworld" and loaded.relations == "alfworld"
    assert loaded.extractor_llm.model.startswith("openai/"), \
        "config.yaml's model, not the dataclass default that litellm cannot route"
    assert loaded.extractor.grounding and loaded.extractor_llm.temperature == 0.0
    assert loaded.alignment.attach_distance == 0.16
    assert load_config(overrides=["sharing.retrieve_k=4"]).sharing.retrieve_k == 4
    assert Config().extractor_llm.model != loaded.extractor_llm.model, \
        "the dataclass defaults differ from config.yaml, which is why experiments load it"
    print("config demo ok: load_config builds config.yaml plus a dataset, outside Hydra's main")


if __name__ == "__main__":
    demo()
