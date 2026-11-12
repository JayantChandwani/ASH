from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Protocol

from ash.agent import Agent, AgentConfig
from ash.agentsnet.registry import make_env
from ash.config import Config
from ash.env import Env
from ash.extractor import Extractor, ExtractorMode
from ash.kg import KGLog
from ash.llm_providers import LLMConfig, make_embedder, make_provider
from ash.sharing import NoSharing, Sharing, SharingMode


class Decider(Protocol):

    @property
    def fallbacks(self) -> int: ...

    def decide(self, observation: dict, knowledge: str, schema: dict) -> dict | None: ...


def build_agents(env: Env, llm_cfg: LLMConfig,
                 agent_cfg: AgentConfig | None = None) -> dict[str, Agent]:
    provider = make_provider(llm_cfg)
    cfg = agent_cfg or AgentConfig()
    return {role: Agent(role, env.prompts[role], provider, cfg.history_turns, cfg.reasoning)
            for role in env.roles}


def schema_for(cfg: Config) -> tuple:
    from ash.global_alignment.relations import load, plain

    relations = load(cfg.relations)
    return plain(relations) if cfg.plain_relations else relations


def make_extractor(cfg: Config, contexts: Mapping[str, str]) -> Extractor:
    relations = schema_for(cfg)
    options: dict[str, Any] = {
        "window": cfg.extractor.window,
        "relations": relations,
        "layout": cfg.extractor.layout,
        "show_own_facts": cfg.extractor.show_own_facts,
        "guidelines": cfg.extractor.guidelines,
        "grounding": cfg.extractor.grounding,
        "forms": cfg.extractor.forms,
        "role_context": cfg.extractor.role_context,
        "ignore_keys": cfg.extractor.ignore_keys,
    }
    if ExtractorMode(cfg.extractor.mode) is ExtractorMode.rules:
        from ash.envs import reader_for

        return Extractor(read=reader_for(cfg), **options)
    return Extractor(llm=make_provider(cfg.extractor_llm), contexts=contexts, **options)


def make_sharing(cfg: Config, roles: Collection[str],
                 contexts: Mapping[str, str] | None = None) -> Sharing:
    mode = SharingMode(cfg.sharing.mode)
    if mode is SharingMode.global_alignment:
        from ash.global_alignment.sharing import GlobalAlignmentSharing
        return GlobalAlignmentSharing(roles, make_extractor(cfg, contexts or {}),
                                      make_embedder(cfg.embedder), cfg.alignment,
                                      relations=schema_for(cfg))
    if mode is SharingMode.text_notes:
        from ash.envs import writer_for
        from ash.text_notes.sharing import TextNotesSharing
        return TextNotesSharing(roles, write=writer_for(cfg))
    if mode is SharingMode.rag_baseline:
        from ash.envs import writer_for
        from ash.rag_baseline.sharing import RAGBaselineSharing
        return RAGBaselineSharing(roles, cfg.rag, write=writer_for(cfg))
    return NoSharing()


def run_protocol(env: Env, agents: Mapping[str, Decider], sharing: Sharing,
                 retrieve_k: int = 8, kg_log: KGLog | None = None,
                 trajectory: list[dict] | None = None) -> dict:
    history: list[dict] = []
    for role in agents:
        sharing.record(role, 0, env.observe(role), None)
    for rd in range(env.rounds):
        received = dict.fromkeys(agents, 0)
        for epoch in range(env.local_epochs):
            for role, agent in agents.items():
                if getattr(env, "done", False):
                    break
                observation = env.observe(role)
                knowledge = sharing.recall(role, observation["terms"], retrieve_k)
                received[role] += len(knowledge.encode())
                action = agent.decide(observation, knowledge, env.action_schema(role))
                accepted = env.act(role, action) if action is not None else False
                if trajectory is not None:
                    trajectory.append({"round": rd, "epoch": epoch, "role": role,
                                       "observation": observation, "knowledge": knowledge,
                                       "thought": getattr(agent, "last_thought", None),
                                       "action": action, "accepted": accepted,
                                       "score": env.score()})
                sharing.record(role, rd, env.observe(role), action)
        stats = sharing.sync()
        history.append({"round": rd, "score": env.score(), "used": dict(env.used),
                        "download": received, **stats})
        if kg_log is not None:
            kg_log.log_round(rd, sharing.stores())

    return {"score": env.score(),
            "rejected": env.rejected,
            "fallbacks": sum(a.fallbacks for a in agents.values()),
            "shared": history[-1]["shared"] if history else 0,
            "history": history}


def run_from_config(cfg: Config, output_dir: Path) -> dict:
    env = make_env(cfg.env, rounds=cfg.simulation.global_rounds,
                   local_epochs=cfg.simulation.local_epochs)
    agents = build_agents(env, cfg.agent_llm, cfg.agent)
    sharing = make_sharing(cfg, env.roles, env.prompts)
    kg_log = KGLog(output_dir / "kg_log.jsonl", enabled=cfg.log_kg)
    return run_protocol(env, agents, sharing, cfg.sharing.retrieve_k, kg_log)


def demo():
    import hashlib
    import tempfile

    import networkx as nx
    import torch

    import ash.agentsnet.runner as runner
    from ash.agentsnet.env import COMMITTER, SCOUT, EnvConfig
    from ash.agentsnet.tasks.vertex_cover import YES, VertexCoverEnv
    from ash.kg import read_log

    class Scripted:
        def __init__(self, role: str):
            self.role = role
            self.fallbacks = 0
            self.i = 0
            self.knowledge: list[str] = []

        def decide(self, observation: dict, knowledge: str, schema: dict) -> dict:
            self.knowledge.append(knowledge)
            if self.role == SCOUT:
                node = observation["terms"][self.i % len(observation["terms"])]
                self.i += 1
                return {"inspect": node}
            for node, answer in observation["answers"].items():
                if answer is None:
                    return {"set": node, "to": YES}
            return {"set": observation["terms"][0], "to": YES}

    def encode(names: list[str]) -> dict:
        return {n: torch.tensor([b / 255 - 0.5 for b in hashlib.sha256(n.encode()).digest()])
                for n in names}

    graph = nx.connected_watts_strogatz_graph(6, 3, 0.3, seed=1)
    nx.set_node_attributes(graph, {n: f"n{n}" for n in graph.nodes}, "name")

    def run(mode: SharingMode) -> tuple[dict, dict[str, Scripted], VertexCoverEnv, Sharing]:
        cfg = Config()
        cfg.sharing.mode = mode
        cfg.extractor.mode = ExtractorMode.rules
        env = VertexCoverEnv(EnvConfig(), rounds=3, local_epochs=2, graph=graph)
        agents = {SCOUT: Scripted(SCOUT), COMMITTER: Scripted(COMMITTER)}
        original = runner.make_embedder
        runner.make_embedder = lambda _cfg: encode
        try:
            sharing = make_sharing(cfg, env.roles, env.prompts)
        finally:
            runner.make_embedder = original
        return run_protocol(env, agents, sharing), agents, env, sharing

    offline = (SharingMode.none, SharingMode.text_notes, SharingMode.global_alignment)
    for mode in offline:
        out, agents, env, _ = run(mode)
        assert len(out["history"]) == 3 and out["rejected"] == 0 and out["fallbacks"] == 0, mode
        assert env.used == {SCOUT: env.budget, COMMITTER: env.budget}, mode
        first_round = agents[COMMITTER].knowledge[:2]
        later = agents[COMMITTER].knowledge[2:]
        assert first_round == ["", ""], "nothing is shared before the first sync"
        if mode is SharingMode.none:
            assert out["shared"] == 0 and not any(later), "no sharing, no knowledge"
        else:
            assert out["shared"] > 0 and any(later), f"{mode.value}: knowledge must arrive"

    from ash.global_alignment.sharing import GlobalAlignmentSharing
    from ash.rag_baseline.sharing import RAGBaselineSharing

    rag_cfg = Config()
    rag_cfg.sharing.mode = SharingMode.rag_baseline
    rag = make_sharing(rag_cfg, (SCOUT, COMMITTER), {})
    assert isinstance(rag, RAGBaselineSharing), type(rag)
    assert rag.server.cfg.engine == rag_cfg.rag.engine, "the rag config reaches the server"

    _, _, env, sharing = run(SharingMode.global_alignment)
    if not isinstance(sharing, GlobalAlignmentSharing):
        raise TypeError(type(sharing))
    server = sharing.server
    shared = set(server.labeled_triples())
    last_set = env.nodes[-1]
    assert (last_set, "HAS_STATE", YES) in shared, "the committer's last action is shared"
    for neighbour in env.neighbors_of(last_set):
        assert any({last_set, neighbour} == {s, o} for s, r, o in shared if r == "CONNECTED_TO"), \
            "the scout's last inspection is shared"
    assert len(server.concepts.slots) == len(env.nodes) + 1, "one slot per node, plus Yes"

    _, agents, _, _ = run(SharingMode.text_notes)
    assert any("The scout inspected" in k for k in agents[COMMITTER].knowledge), \
        "text_notes passes the scout's inspections to the committer as text"
    assert not any("score" in k for k in agents[COMMITTER].knowledge), \
        "the scout's score never reaches the committer"

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Config(log_kg=True)
        cfg.sharing.mode = SharingMode.text_notes
        cfg.extractor.mode = ExtractorMode.rules
        env = VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=1, graph=graph)
        log = KGLog(Path(tmp) / "kg_log.jsonl", enabled=cfg.log_kg)
        run_protocol(env, {SCOUT: Scripted(SCOUT), COMMITTER: Scripted(COMMITTER)},
                     make_sharing(cfg, env.roles), kg_log=log)
        rounds = read_log(Path(tmp) / "kg_log.jsonl")
        assert [r["round"] for r in rounds] == [0, 1]
        assert set(rounds[-1]["graphs"]) == {"global", SCOUT, COMMITTER}

    print(f"agentsnet runner demo ok: {[m.value for m in offline]} run end to end, "
          "rag_baseline is wired and builds its engine lazily, "
          "the log records every round")


if __name__ == "__main__":
    demo()
