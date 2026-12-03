from __future__ import annotations

import copy
import json
import random
import time
import zlib
from pathlib import Path
from typing import cast

import hydra
import torch
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ash.agent import Agent
from ash.config import Config
from ash.env import Env
from ash.envs import make_env
from ash.envs.agentsnet.env import COMMITTER, SCOUT, SOLO, GraphTaskEnv, load_graph
from ash.global_alignment.sharing import GlobalAlignmentSharing
from ash.kg import KGLog
from ash.logger import get_logger, setup_logging
from ash.probes import tally as tally_probes
from ash.runner import build_agents, make_sharing, run_protocol
from ash.sharing import SharingMode

log = get_logger(__name__)

ConfigStore.instance().store(name="base_config", node=Config)

PERFECT = 1 - 1e-9


class Recorder:

    def __init__(self, agent: Agent):
        self.agent = agent
        self.actions: list[dict | None] = []
        self.knowledge_chars: list[int] = []

    @property
    def fallbacks(self) -> int:
        return self.agent.fallbacks

    @property
    def last_thought(self) -> str | None:
        return self.agent.last_thought

    @property
    def last_goal(self) -> str | None:
        return self.agent.last_goal

    def probe(self, observation: dict, knowledge: str, question, retrieved: str | None = ""):
        return self.agent.probe(observation, knowledge, question, retrieved)

    def decide(self, observation: dict, knowledge: str, schema: dict) -> dict | None:
        self.knowledge_chars.append(len(knowledge))
        action = self.agent.decide(observation, knowledge, schema)
        self.actions.append(action)
        return action


def count_uploads(sharing) -> dict[str, int]:
    counts = {"items": 0}
    for client in getattr(sharing, "clients", {}).values():
        send = client.send

        def counted(send=send):
            payload = send()
            counts["items"] += sum(len(payload.get(k, ()))
                                   for k in ("asserted", "entities", "notes", "facts"))
            return payload

        client.send = counted
    return counts


def fact_quality(env: GraphTaskEnv, sharing: GlobalAlignmentSharing) -> dict:
    true_edges = {frozenset((env.graph.nodes[u]["name"], env.graph.nodes[v]["name"]))
                  for u, v in env.graph.edges}
    shared = sharing.server.labeled_triples()
    edges = {frozenset((s, o)) for s, r, o in shared if r == "CONNECTED_TO"}
    answers = [(s, o) for s, r, o in shared if r == "HAS_STATE"]
    right = sum(env.answers.get(s) == o for s, o in answers)
    return {"edges_true": len(edges & true_edges), "edges_false": len(edges - true_edges),
            "edge_recall": len(edges & true_edges) / len(true_edges) if true_edges else 0.0,
            "answers_right": right, "answers_wrong": len(answers) - right,
            "other_facts": sum(r not in ("CONNECTED_TO", "HAS_STATE") for _, r, _ in shared),
            "relations": sorted({r for _, r, _ in shared}),
            "disputes": len(sharing.server.disputed()), "overruled": sharing.server.overruled}


def wasted(actions: list[dict | None], key: str) -> tuple[int, int]:
    done = [tuple(sorted(a.items())) if key == "set" else a[key]
            for a in actions if isinstance(a, dict) and key in a]
    return len(done), len(done) - len(set(done))


def goal_of(env) -> str | None:
    return getattr(env, "task", None) or getattr(env, "instruction", None)


def write_trajectory(path: Path, run_id: str, env, steps: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(json.dumps({"run_id": run_id, "goal": goal_of(env), "roles": list(env.roles)}) + "\n")
        for step in steps:
            f.write(json.dumps(step, default=str) + "\n")


def probe_seed_of(env, seed: int) -> int:
    env_cfg = getattr(env, "cfg", None)
    parts = [type(env).__name__, str(seed)]
    parts += [str(getattr(env_cfg, name, "")) for name in
              ("graph_model", "graph_size", "graph_index", "game_index", "goal_index")]
    return zlib.crc32("|".join(parts).encode()) % (2 ** 31)


def build_env(cfg: Config, spec: dict | None = None, graphs: dict | None = None) -> Env:
    spec = spec or {}
    graphs = {} if graphs is None else graphs
    if "goal" in spec:
        cfg.webshop.goal_index = spec["goal"]
        return make_env(cfg)
    if "game" in spec:
        cfg.alfworld.game_index = spec["game"]
        return make_env(cfg)
    key = (spec.get("graph_model", cfg.env.graph_model),
           spec.get("graph_size", cfg.env.graph_size),
           spec.get("graph_index", cfg.env.graph_index))
    if key not in graphs:
        cfg.env.graph_model, cfg.env.graph_size, cfg.env.graph_index = key
        graphs[key] = load_graph(cfg.env)
    return make_env(cfg, graph=graphs[key])


def run_one(cfg: Config, env: Env, seed: int,
            kg_path: Path | None = None,
            trajectory: list[dict] | None = None) -> dict:
    cfg = copy.deepcopy(cfg)
    random.seed(seed)
    torch.manual_seed(seed)
    agents = {role: Recorder(agent)
              for role, agent in build_agents(env, cfg.agent_llm, cfg.agent).items()}
    sharing = make_sharing(cfg, env.roles, env.prompts)
    uploads = count_uploads(sharing)
    kg_log = KGLog(kg_path, enabled=True) if kg_path is not None else None

    graph_task = isinstance(env, GraphTaskEnv)
    start = time.monotonic()
    result = run_protocol(env, agents, sharing, cfg.sharing.retrieve_k, kg_log, trajectory,
                          probe_every=(cfg.experiment.probe_every
                                       if SharingMode(cfg.sharing.mode) is not SharingMode.none
                                       else 0),
                          probe_seed=probe_seed_of(env, seed),
                          probe_retrieval=cfg.experiment.probe_retrieval,
                          budget_chars=cfg.sharing.budget_chars,
                          query_self=cfg.sharing.query_self)
    solo_agent = agents.get(SOLO)
    inspector = solo_agent or agents.get(SCOUT)
    committer = solo_agent or agents.get(COMMITTER)
    inspections, repeated_inspections = (wasted(inspector.actions, "inspect")
                                         if graph_task and inspector else (0, 0))
    sets, repeated_sets = (wasted(committer.actions, "set")
                           if graph_task and committer else (0, 0))
    chars = [c for a in agents.values() for c in a.knowledge_chars]
    prompt_chars = [c for a in agents.values() for c in a.agent.prompt_chars]
    prompt_tokens = [c for a in agents.values() for c in a.agent.prompt_tokens]
    decisions = sum(len(a.actions) for a in agents.values())
    record = {
        "goal": goal_of(env),
        "score": result["score"], "perfect": result["score"] >= PERFECT,
        "score_by_round": [h["score"] for h in result["history"]],
        **env.breakdown(),
        "shared": result["shared"], "uploaded_items": uploads["items"],
        "upload_bytes": sum(sum(h.get("upload", {}).values()) for h in result["history"]),
        "download_bytes": sum(sum(h.get("download", {}).values()) for h in result["history"]),
        "context_chars_mean": sum(chars) / len(chars) if chars else 0.0,
        "prompt_chars_mean": sum(prompt_chars) / len(prompt_chars) if prompt_chars else 0.0,
        "prompt_tokens_mean": sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else 0.0,
        "inspections": inspections, "repeated_inspections": repeated_inspections,
        "sets": sets, "repeated_sets": repeated_sets,
        "fallbacks": result["fallbacks"], "rejected": result["rejected"],
        "trimmed_turns": sum(a.agent.trimmed for a in agents.values()),
        "agent_calls": decisions,
        **tally_probes(result["probes"]),
        "probe_calls": sum(a.agent.probe_calls for a in agents.values()),
        "probes": result["probes"],
        "seconds": round(time.monotonic() - start, 1),
    }
    if isinstance(sharing, GlobalAlignmentSharing) and graph_task:
        record.update(fact_quality(env, sharing))
    return record


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(raw: DictConfig) -> None:
    cfg = cast(Config, OmegaConf.to_object(raw))
    setup_logging(cfg.debug)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    log.info("composed config:\n%s", OmegaConf.to_yaml(raw))

    env = build_env(cfg)
    kg_path = output_dir / "kg_log.jsonl" if cfg.log_kg else None
    result = run_one(cfg, env, cfg.simulation.seed, kg_path)

    (output_dir / "results.json").write_text(json.dumps(
        {"config": OmegaConf.to_container(raw, resolve=True), **result}, indent=2))
    log.info("score %.3f, shared %d, results -> %s", result["score"], result["shared"],
             output_dir / "results.json")


if __name__ == "__main__":
    main()
