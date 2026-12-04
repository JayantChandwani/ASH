from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Protocol

from ash.agent import Agent, AgentConfig
from ash.config import Config
from ash.env import Env
from ash.extractor import Extractor, ExtractorMode
from ash.global_alignment.relations import schema_for
from ash.kg import KGLog
from ash.llm_providers import LLMConfig, make_embedder, make_provider
from ash.probes import record as record_probe
from ash.retrieval import self_terms
from ash.sharing import NoSharing, Sharing, SharingMode, fit


class Decider(Protocol):

    @property
    def fallbacks(self) -> int: ...

    def decide(self, observation: dict, knowledge: str, schema: dict) -> dict | None: ...


def build_agents(env: Env, llm_cfg: LLMConfig,
                 agent_cfg: AgentConfig | None = None) -> dict[str, Agent]:
    provider = make_provider(llm_cfg)
    cfg = agent_cfg or AgentConfig()
    return {role: Agent(role, env.prompts[role], provider, cfg.history_turns, cfg.reasoning,
                        teammates=len(env.roles) > 1)
            for role in env.roles}


def make_extractor(cfg: Config, contexts: Mapping[str, str]) -> Extractor:
    relations = schema_for(cfg.relations, typed=not cfg.plain_relations)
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
                                      relations=schema_for(cfg.relations,
                                                           typed=not cfg.plain_relations))
    if mode is SharingMode.text_notes:
        from ash.envs import writer_for
        from ash.text_notes.sharing import TextNotesSharing
        from ash.text_notes.writer import NotesWriter, WriterKind
        if WriterKind(cfg.sharing.writer) is WriterKind.raw:
            return TextNotesSharing(roles, write=writer_for(cfg))
        writer = NotesWriter(make_provider(cfg.extractor_llm), window=cfg.extractor.window,
                             contexts=contexts, layout=cfg.extractor.layout,
                             role_context=cfg.extractor.role_context,
                             ignore_keys=cfg.extractor.ignore_keys,
                             note_chars=cfg.sharing.note_chars)
        return TextNotesSharing(roles, notes=writer)
    if mode in (SharingMode.facts_text, SharingMode.facts_newest):
        from ash.text_notes.facts import FactsTextSharing
        return FactsTextSharing(roles, make_extractor(cfg, contexts or {}),
                                relations=schema_for(cfg.relations,
                                                     typed=not cfg.plain_relations),
                                newest=mode is SharingMode.facts_newest)
    if mode is SharingMode.mem0_style:
        from ash.mem0_baseline.sharing import Mem0StyleSharing
        return Mem0StyleSharing(roles, make_extractor(cfg, contexts or {}),
                                make_provider(cfg.extractor_llm),
                                make_embedder(cfg.embedder))
    if mode is SharingMode.zep_style:
        from ash.zep_baseline.sharing import ZepStyleSharing
        return ZepStyleSharing(roles, make_extractor(cfg, contexts or {}),
                               make_provider(cfg.extractor_llm),
                               make_embedder(cfg.embedder))
    if mode is SharingMode.rag_baseline:
        from ash.envs import writer_for
        from ash.rag_baseline.sharing import RAGBaselineSharing
        return RAGBaselineSharing(roles, cfg.rag, write=writer_for(cfg))
    return NoSharing()


def recall_for(sharing: Sharing, role: str, terms: list[str], k: int,
               budget_chars: int) -> str:
    if budget_chars <= 0:
        return sharing.recall(role, terms, k)
    return fit(sharing.recall_items(role, terms, max(k, 64)), budget_chars)


def run_protocol(env: Env, agents: Mapping[str, Decider], sharing: Sharing,
                 retrieve_k: int = 8, kg_log: KGLog | None = None,
                 trajectory: list[dict] | None = None,
                 probe_every: int = 0, probe_seed: int = 0,
                 query_self: bool = True, probe_retrieval: str = "question",
                 budget_chars: int = 0) -> dict:
    if probe_retrieval not in ("question", "decision"):
        raise ValueError(f"unknown probe retrieval {probe_retrieval!r}")
    history: list[dict] = []
    asked_probes: list[dict] = []
    decided = dict.fromkeys(agents, 0)
    asked = dict.fromkeys(agents, 0)
    probing = probe_every > 0
    evidence: Any = getattr(env, "evidence", None)
    ask_question: Any = getattr(env, "probe", None)
    prepare: Any = getattr(env, "prepare_probes", None)
    probe_count: int = getattr(env, "probe_count", 0)
    probers: dict[str, Any] = {role: getattr(a, "probe", None) for role, a in agents.items()}
    if probing:
        if ask_question is None or prepare is None:
            raise ValueError(f"{type(env).__name__} cannot be probed")
        if any(fn is None for fn in probers.values()):
            raise ValueError("every agent must be able to answer a probe")
        prepare(probe_seed)
    for role in agents:
        sharing.record(role, 0, env.observe(role), None)
    for rd in range(env.rounds):
        received = dict.fromkeys(agents, 0)
        for epoch in range(env.local_epochs):
            for role, agent in agents.items():
                if getattr(env, "done", False):
                    break
                observation = env.observe(role)
                query = list(observation["terms"])
                if query_self:
                    query += [w for w in self_terms(getattr(agent, "last_goal", None))
                              if w not in query]
                knowledge = recall_for(sharing, role, query, retrieve_k, budget_chars)
                received[role] += len(knowledge.encode())
                probe = None
                if probing and decided[role] % probe_every == 0:
                    question = ask_question(asked[role], role)
                    skipped = 0
                    while question is None and skipped < probe_count:
                        asked[role] += 1
                        question = ask_question(asked[role], role)
                        skipped += 1
                    if question is not None:
                        if probe_retrieval == "decision":
                            retrieved = knowledge
                            reply = probers[role](observation, knowledge, question, None)
                        else:
                            retrieved = recall_for(sharing, role, list(question.terms),
                                                   retrieve_k, budget_chars)
                            reply = probers[role](observation, knowledge, question, retrieved)
                        in_context = evidence(question, retrieved) if evidence else None
                        probe = record_probe(role, decided[role], question, reply, retrieved,
                                             in_context)
                        asked_probes.append(probe)
                        asked[role] += 1
                decided[role] += 1
                action = agent.decide(observation, knowledge, env.action_schema(role))
                accepted = env.act(role, action) if action is not None else False
                if trajectory is not None:
                    trajectory.append({"round": rd, "epoch": epoch, "role": role,
                                       "observation": observation, "query": query,
                                       "knowledge": knowledge,
                                       "thought": getattr(agent, "last_thought", None),
                                       "probe": probe,
                                       "action": action, "accepted": accepted,
                                       "score": env.score()})
                sharing.record(role, rd, env.observe(role), action)
        stats = sharing.sync()
        mark_shared = getattr(env, "mark_shared", None)
        if mark_shared is not None:
            mark_shared()
        history.append({"round": rd, "score": env.score(), "used": dict(env.used),
                        "download": received, **stats})
        if kg_log is not None:
            kg_log.log_round(rd, sharing.stores())

    return {"score": env.score(),
            "rejected": env.rejected,
            "fallbacks": sum(a.fallbacks for a in agents.values()),
            "shared": history[-1]["shared"] if history else 0,
            "probes": asked_probes,
            "history": history}


def demo():
    import hashlib
    import tempfile

    import networkx as nx
    import torch

    import ash.runner as runner
    from ash.envs.agentsnet.env import COMMITTER, SCOUT, EnvConfig
    from ash.envs.agentsnet.tasks.vertex_cover import YES, VertexCoverEnv
    from ash.kg import read_log

    class Scripted:
        def __init__(self, role: str):
            self.role = role
            self.fallbacks = 0
            self.i = 0
            self.knowledge: list[str] = []
            self.asks: list[str] = []
            self.probe_contexts: list[str | None] = []

        def probe(self, observation: dict, knowledge: str, question,
                  retrieved: str | None = "") -> str:
            self.asks.append(question.text)
            self.probe_contexts.append(retrieved)
            return question.options[0]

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
        cfg.sharing.writer = "raw"
        env = VertexCoverEnv(EnvConfig(), rounds=3, local_epochs=2, graph=graph)
        agents = {SCOUT: Scripted(SCOUT), COMMITTER: Scripted(COMMITTER)}
        original = runner.make_embedder
        runner.make_embedder = lambda _cfg: encode
        try:
            sharing = make_sharing(cfg, env.roles, env.prompts)
        finally:
            runner.make_embedder = original
        return run_protocol(env, agents, sharing), agents, env, sharing

    offline = (SharingMode.none, SharingMode.text_notes, SharingMode.global_alignment,
               SharingMode.facts_text, SharingMode.facts_newest)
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

    llm_cfg = Config()
    llm_cfg.sharing.mode = SharingMode.text_notes
    from ash.text_notes.sharing import TextNotesSharing
    written = make_sharing(llm_cfg, (SCOUT, COMMITTER), {})
    assert isinstance(written, TextNotesSharing) and written.notes is not None, \
        "text_notes uses the llm writer unless the raw writer is asked for"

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

    labels = {i: slot.label for i, slot in enumerate(server.concepts.slots)}
    settled = {("n0", "CONNECTED_TO", "n2"): "scout", ("n0", "CONNECTED_TO", "n4"): "scout",
               ("n0", "CONNECTED_TO", "n5"): "scout", ("n0", "HAS_STATE", "Yes"): "committer",
               ("n1", "CONNECTED_TO", "n3"): "scout", ("n1", "HAS_STATE", "Yes"): "committer",
               ("n2", "CONNECTED_TO", "n3"): "scout", ("n2", "HAS_STATE", "Yes"): "committer",
               ("n3", "HAS_STATE", "Yes"): "committer", ("n4", "CONNECTED_TO", "n3"): "scout",
               ("n4", "HAS_STATE", "Yes"): "committer", ("n5", "HAS_STATE", "Yes"): "committer"}
    arriving = {("n0", "CONNECTED_TO", "n2"): 1, ("n0", "CONNECTED_TO", "n4"): 1,
                ("n0", "CONNECTED_TO", "n5"): 1, ("n0", "HAS_STATE", "Yes"): 1,
                ("n1", "CONNECTED_TO", "n3"): 1, ("n1", "HAS_STATE", "Yes"): 1,
                ("n2", "CONNECTED_TO", "n3"): 2, ("n2", "HAS_STATE", "Yes"): 2,
                ("n3", "HAS_STATE", "Yes"): 2, ("n4", "CONNECTED_TO", "n3"): 2,
                ("n4", "HAS_STATE", "Yes"): 3, ("n5", "HAS_STATE", "Yes"): 3}
    written = {(labels[s], server.relations[r].name, labels[o]): dict(support)
               for (s, r, o), support in server.facts.items()}
    assert written == {fact: {source: arriving[fact] - 1}
                       for fact, source in settled.items()}, \
        "a live run settles exactly as before, stamped with the round seen not the one it arrived in"
    assert all(max(support.values()) <= server.round - 1 for support in server.facts.values()), \
        "no fact claims a round that has not happened"

    _, agents, _, _ = run(SharingMode.text_notes)
    assert any("The scout inspected" in k for k in agents[COMMITTER].knowledge), \
        "text_notes passes the scout's inspections to the committer as text"
    assert not any("score" in k for k in agents[COMMITTER].knowledge), \
        "the scout's score never reaches the committer"

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Config(log_kg=True)
        cfg.sharing.mode = SharingMode.text_notes
        cfg.extractor.mode = ExtractorMode.rules
        cfg.sharing.writer = "raw"
        env = VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=1, graph=graph)
        log = KGLog(Path(tmp) / "kg_log.jsonl", enabled=cfg.log_kg)
        run_protocol(env, {SCOUT: Scripted(SCOUT), COMMITTER: Scripted(COMMITTER)},
                     make_sharing(cfg, env.roles), kg_log=log)
        rounds = read_log(Path(tmp) / "kg_log.jsonl")
        assert [r["round"] for r in rounds] == [0, 1]
        assert set(rounds[-1]["graphs"]) == {"global", SCOUT, COMMITTER}

    def probed(mode: SharingMode, every: int, retrieval: str = "question"):
        cfg = Config()
        cfg.sharing.mode = mode
        cfg.extractor.mode = ExtractorMode.rules
        cfg.sharing.writer = "raw"
        env = VertexCoverEnv(EnvConfig(), rounds=3, local_epochs=2, graph=graph)
        agents = {SCOUT: Scripted(SCOUT), COMMITTER: Scripted(COMMITTER)}
        sharing = make_sharing(cfg, env.roles, env.prompts)
        traj: list[dict] = []
        out = run_protocol(env, agents, sharing, 4, None, traj,
                           probe_every=every, probe_seed=5, probe_retrieval=retrieval)
        return out, agents, env, sharing, traj

    def stored(sharing) -> int:
        return len(sharing.stores()["global"].snapshot()["nodes"])

    quiet, quiet_agents, quiet_env, quiet_share, quiet_traj = probed(SharingMode.text_notes, 0)
    loud, loud_agents, loud_env, loud_share, loud_traj = probed(SharingMode.text_notes, 2)
    assert not quiet["probes"], "probes are off by default"
    assert loud["probes"], "probe_every asks questions"
    assert len(loud["probes"]) == sum(1 for t in loud_traj if t["probe"]), \
        "every probe reaches the trajectory"
    assert [t["action"] for t in quiet_traj] == [t["action"] for t in loud_traj], \
        "a probe never changes an action"
    assert loud_env.used == quiet_env.used and loud["score"] == quiet["score"]
    assert stored(loud_share) == stored(quiet_share), "a probe never reaches the store"
    same, same_agents, _, _, _ = probed(SharingMode.none, 2)
    assert same_agents[SCOUT].asks == loud_agents[SCOUT].asks, \
        "every arm of a task is asked the same questions"
    assert [p["text"] for p in same["probes"]] == [p["text"] for p in loud["probes"]]
    late = [p for p in loud["probes"] if p["retrieved"]]
    assert late, "once something is shared, probes retrieve knowledge about the question"
    assert any(any(term in p["retrieved"] for term in p["terms"]) for p in late), \
        "probe retrieval is keyed on the entities the question asks about"
    decided, decided_agents, _, _, decided_traj = probed(SharingMode.global_alignment, 2,
                                                         "decision")
    assert all(context is None for agent in decided_agents.values()
               for context in agent.probe_contexts), \
        "decision mode sends no second block, so the agent never sees its knowledge twice"
    matched = [step for step in decided_traj if step["probe"]]
    assert matched, "decision mode still asks questions"
    assert all(step["probe"]["retrieved"] == step["knowledge"] for step in matched), \
        "decision mode never searches again: the probe answers from what the decision got"
    assert all((step["probe"]["answer_in_context"] is None) == (step["probe"]["answer"] != "yes")
               for step in matched), \
        "only a yes can be stated by a fact; a no is left out rather than counted as missing"
    committer = loud_agents[COMMITTER]
    for probe, context in zip([p for p in loud["probes"] if p["role"] == COMMITTER],
                              committer.probe_contexts, strict=True):
        assert all(line in context for line in probe["retrieved"].splitlines()), \
            "the probe sees what was retrieved for it"
    assert quiet_agents[COMMITTER].knowledge == committer.knowledge, \
        "probe retrieval never reaches the decision context"
    assert not same["probes"] or all(not p["retrieved"] for p in same["probes"]), \
        "an arm that shares nothing retrieves nothing"

    class Spy(NoSharing):
        def __init__(self):
            self.asked: list[list[str]] = []

        def recall(self, role, terms, k):
            self.asked.append(list(terms))
            return ""

    class Planner(Scripted):
        def __init__(self, role: str):
            super().__init__(role)
            self.last_goal: str | None = None
            self.last_thought: str | None = None

        def decide(self, observation: dict, knowledge: str, schema: dict) -> dict:
            self.last_goal, self.last_thought = "find the cover around node n4", "n2 is open"
            return super().decide(observation, knowledge, schema)

    def queried(query_self: bool) -> tuple[Spy, list[dict]]:
        env = VertexCoverEnv(EnvConfig(), rounds=1, local_epochs=2, graph=graph)
        spy, traj = Spy(), []
        run_protocol(env, {SCOUT: Planner(SCOUT), COMMITTER: Planner(COMMITTER)}, spy,
                     4, None, traj, query_self=query_self)
        return spy, traj

    spy, traj = queried(True)
    first, later = spy.asked[0], spy.asked[2]
    assert "cover" not in first, "before its first reply an agent searches on what it sees"
    assert {"cover", "node", "n4"} <= set(later), later
    assert "open" not in later, "the thought is never a search term; it is too noisy"
    assert "the" not in later and "find" not in later, "filler words are dropped"
    assert later.count("n4") == 1, "a word already on screen is not added twice"
    assert traj[2]["query"] == later, "the trajectory keeps the terms actually used"
    quiet, _ = queried(False)
    assert "cover" not in quiet.asked[2], "query_self=False searches on the screen only"

    from ash.config import load_config

    for mode in SharingMode:
        cfg = load_config()
        cfg.sharing.mode = mode
        built = make_sharing(cfg, ["scout", "executor"], {})
        assert hasattr(built, "recall_items"), f"{mode.value} has no recall_items"
        assert isinstance(built, NoSharing) is (mode is SharingMode.none), \
            f"{mode.value} fell through to NoSharing instead of building its own arm"

    print(f"agentsnet runner demo ok: {[m.value for m in offline]} run end to end, "
          "rag_baseline is wired and builds its engine lazily, "
          "the log records every round, probes change neither action nor store, and "
          "agents search with their own goal as well as the screen")


if __name__ == "__main__":
    demo()
