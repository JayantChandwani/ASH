from __future__ import annotations

from dataclasses import dataclass, field

from ash.agentsnet.env import EnvConfig
from ash.extractor import ExtractorConfig
from ash.fl.simulation import SimulationConfig
from ash.global_alignment.server import AlignmentConfig
from ash.llm_providers import EmbedderConfig, LLMConfig
from ash.sharing import SharingConfig


@dataclass
class Config:
    debug: bool = False
    log_kg: bool = False
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    sharing: SharingConfig = field(default_factory=SharingConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    extractor: ExtractorConfig = field(default_factory=ExtractorConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    extractor_llm: LLMConfig = field(default_factory=LLMConfig)
    agent_llm: LLMConfig = field(default_factory=LLMConfig)
