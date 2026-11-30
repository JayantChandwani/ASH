from __future__ import annotations

from dataclasses import dataclass, field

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
