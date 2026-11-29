from __future__ import annotations

import random
from typing import Any

from ash.envs.agentsnet.tasks.matching import NONE
from ash.envs.agentsnet.tasks.vertex_cover import NO, YES
from ash.envs.alfworld.multi import CARRIED, FakeEngine
from ash.kg import Triple
from experiments.scenarios import truth

GO_TO = "go to "
TAKE = "take "
MOVE = "move "
OPEN = "open "


class AlfWorldScout:

    def __init__(self) -> None:
        self.queue: list[str] | None = None
        self.pending: str | None = None
        self.opened: list[str] = []
        self.visited: list[str] = []
        self.fallbacks = 0
        self.round = 0

    def decide(self, observation: dict, knowledge: str,
               schema: dict) -> dict | None:
        commands = list(observation["commands"])
        if self.queue is None:
            self.queue = sorted({c[len(GO_TO):] for c in commands if c.startswith(GO_TO)})
        if self.pending is not None:
            target, self.pending = self.pending, None
            if f"{OPEN}{target}" in commands:
                self.opened.append(target)
                return {"action": f"{OPEN}{target}"}
        while self.queue:
            target = self.queue.pop(0)
            if f"{GO_TO}{target}" in commands:
                self.pending = target
                self.visited.append(target)
                return {"action": f"{GO_TO}{target}"}
        return {"action": "look"} if "look" in commands else None


class AlfWorldMover:

    def __init__(self, engine: Any, moves: int, seed: int = 0,
                 holder: str = truth.HELD_BY, read=truth.alfworld):
        self.engine = engine
        self.moves = moves
        self.seed = seed
        self.holder = holder
        self.read = read
        self.rng = random.Random(seed)
        self.queue: list[tuple[str, str]] | None = None
        self.obj = ""
        self.source = ""
        self.target = ""
        self.candidates: list[str] = []
        self.phase: str | None = None
        self.made: list[tuple[str, str, str]] = []
        self.skipped = 0
        self.returned = 0
        self.fallbacks = 0
        self.round = 0

    def usable(self) -> list[str]:
        closed = {t.subject for t in self.read(self.engine, self.holder)
                  if t.predicate == "opened" and t.object == "False"}
        return [r for r in self.engine.receptacles() if r not in closed]

    def _located(self) -> list[tuple[str, str]]:
        usable = set(self.usable())
        found = [(t.subject, t.object) for t in self.read(self.engine, self.holder)
                 if t.predicate == "inReceptacle" and t.object in usable]
        self.rng.shuffle(found)
        return found

    def _finish(self) -> None:
        self.phase = None
        self.candidates = []

    def _next(self) -> bool:
        if self.queue is None:
            self.queue = self._located()
        while self.queue and len(self.made) < self.moves:
            self.obj, self.source = self.queue.pop(0)
            self.phase = "source"
            return True
        return False

    def decide(self, observation: dict, knowledge: str,
               schema: dict) -> dict | None:
        commands = list(observation["commands"])
        while True:
            if self.phase is None and not self._next():
                return {"action": "look"} if "look" in commands else None
            if self.phase == "source":
                command = f"{GO_TO}{self.source}"
                if command not in commands:
                    self._finish()
                    continue
                self.phase = "take"
                return {"action": command}
            if self.phase == "take":
                command = f"{TAKE}{self.obj} from {self.source}"
                if command not in commands:
                    self._finish()
                    continue
                self.candidates = [r for r in self.usable() if r != self.source]
                self.rng.shuffle(self.candidates)
                self.phase = "target"
                return {"action": command}
            if self.phase == "target":
                if not self.candidates:
                    self.phase = "back"
                    continue
                self.target = self.candidates.pop(0)
                command = f"{GO_TO}{self.target}"
                if command not in commands:
                    continue
                self.phase = "place"
                return {"action": command}
            if self.phase == "place":
                command = f"{MOVE}{self.obj} to {self.target}"
                if command in commands:
                    self.made.append((self.obj, self.source, self.target))
                    self._finish()
                    return {"action": command}
                self.skipped += 1
                self.phase = "target"
                continue
            if self.phase == "back":
                command = f"{GO_TO}{self.source}"
                if command not in commands:
                    self.fallbacks += 1
                    self._finish()
                    continue
                self.phase = "return"
                return {"action": command}
            if self.phase == "return":
                command = f"{MOVE}{self.obj} to {self.source}"
                self.returned += 1
                self._finish()
                if command in commands:
                    return {"action": command}
                self.fallbacks += 1
                continue
            return None


class GraphScout:

    def __init__(self, nodes: list[str], seed: int = 0) -> None:
        self.order = list(nodes)
        random.Random(seed).shuffle(self.order)
        self.index = 0
        self.inspected: list[str] = []
        self.fallbacks = 0
        self.round = 0

    def decide(self, observation: dict, knowledge: str,
               schema: dict) -> dict | None:
        terms = set(observation["terms"])
        while self.index < len(self.order):
            node = self.order[self.index]
            self.index += 1
            if node in terms:
                self.inspected.append(node)
                return {"inspect": node}
        return None


class GraphCommitter:

    def __init__(self, env: Any, change: str = "high", seed: int = 0,
                 revise_from: int = 3, per_round: int = 2) -> None:
        self.env = env
        self.change = change
        self.seed = seed
        self.revise_from = revise_from
        self.per_round = per_round
        self.rng = random.Random(seed)
        self.settled: set[str] = set()
        self.revised: list[str] = []
        self.fallbacks = 0
        self.round = 0

    def _cover(self) -> dict[str, str]:
        chosen: set[int] = set()
        for u, v in self.env.graph.edges():
            if u not in chosen and v not in chosen:
                chosen.add(u)
        for node in sorted(chosen):
            if all(n in chosen for n in self.env.graph.neighbors(node)):
                chosen.discard(node)
        return {name: (YES if self.env.node_of[name] in chosen else NO)
                for name in self.env.nodes}

    def _matching(self) -> dict[str, str]:
        out: dict[str, str] = dict.fromkeys(self.env.nodes, NONE)
        taken: set[str] = set()
        for name in self.env.nodes:
            if name in taken:
                continue
            partner = next((n for n in self.env.neighbors_of(name) if n not in taken), None)
            if partner is None:
                continue
            out[name], out[partner] = partner, name
            taken |= {name, partner}
        return out

    def answers(self) -> dict[str, str]:
        return self._cover() if self.env.cfg.task == "vertex_cover" else self._matching()

    def decide(self, observation: dict, knowledge: str,
               schema: dict) -> dict | None:
        current = dict(observation["answers"])
        wanted = self.answers()
        for node in self.env.nodes:
            if current.get(node) is None:
                self.settled.add(node)
                return {"set": node, "to": wanted[node]}
        if self.change != "high" or self.round < self.revise_from:
            return None
        others = [n for n in self.env.nodes if wanted[n] != NONE]
        for _ in range(self.per_round):
            node = self.rng.choice(others)
            rival = next((n for n in self.env.neighbors_of(node)
                          if wanted[n] != NONE and n != node), None)
            if rival is None:
                continue
            self.revised.append(node)
            return {"set": node, "to": wanted[rival]}
        return None


def make(dataset: str, env: Any, change: str, seed: int = 0,
         read: Any = truth.alfworld) -> dict[str, Any]:
    if dataset == "alfworld":
        moves = 6 if change == "high" else 2
        return {"scout": AlfWorldScout(),
                "executor": AlfWorldMover(env.engine, moves=moves, seed=seed, read=read)}
    return {"scout": GraphScout(env.nodes, seed=seed),
            "committer": GraphCommitter(env, change=change, seed=seed)}


def demo():
    class MovingEngine(FakeEngine):

        def _reset(self):
            super()._reset()
            self.mug_at = "desk 1"

        def _commands(self):
            out = [f"{GO_TO}{r}" for room in self.rooms for r in room.receptacles]
            if not self.held and self.mug_at == self.at:
                out.append("take mug 1 from desk 1")
            if self.held:
                out += [f"{MOVE}mug 1 to {r}" for room in self.rooms for r in room.receptacles]
            return out

        def step(self, command):
            cmd = command if isinstance(command, str) else command[0]
            text = "Nothing happens."
            if cmd.startswith(GO_TO):
                target = cmd[len(GO_TO):]
                room = next((r for r in self.rooms if target in r.receptacles), None)
                if room is not None:
                    self.loc, self.at = room.name, target
                    text = f"You arrive at {target}."
            elif cmd.startswith(TAKE) and self.mug_at == self.at:
                self.held.append("mug 1")
                text = "You pick up the mug 1."
            elif cmd.startswith(MOVE) and self.held:
                target = cmd[len(MOVE):].rpartition(" to ")[2]
                self.held.remove("mug 1")
                self.mug_at = target
                text = f"You move the mug 1 to the {target}."
            self._limit.nb_steps += 1
            return ([text], [0], [False],
                    {"admissible_commands": [list(self._commands())], "won": [False]})

        def location_of(self, name):
            if name == "mug 1":
                return CARRIED if "mug 1" in self.held else self.mug_at
            return super().location_of(name)

    def moving_truth(engine, holder=truth.HELD_BY):
        out = [Triple("key 1", "inReceptacle", "drawer 1"),
               Triple("drawer 1", "opened", "False")]
        if "mug 1" not in engine.held:
            out.append(Triple("mug 1", "inReceptacle", engine.mug_at))
        return out

    from ash.envs.alfworld.env import EXECUTOR, SCOUT, AlfWorldConfig
    from ash.envs.alfworld.multi import MultiAgentAlfWorld

    scout_engine = FakeEngine()
    watched = MultiAgentAlfWorld(AlfWorldConfig(), rounds=2, local_epochs=4,
                                 engine=scout_engine)
    scout = AlfWorldScout()
    for _ in range(12):
        action = scout.decide(watched.observe(SCOUT), "", {})
        if action is None or not watched.act(SCOUT, action):
            break
    assert scout.visited == ["bed 1", "desk 1", "drawer 1"], scout.visited
    assert len(set(scout.visited)) == len(scout.visited), "every receptacle is visited once"
    assert scout.opened == ["drawer 1"], "only the closed receptacle is opened"

    engine = MovingEngine()
    house = MultiAgentAlfWorld(AlfWorldConfig(), rounds=4, local_epochs=4, engine=engine)
    mover = AlfWorldMover(engine, moves=1, seed=1, read=moving_truth)
    for _ in range(12):
        action = mover.decide(house.observe(EXECUTOR), "", {})
        if action is None or not house.act(EXECUTOR, action):
            break
    assert mover.made, "the mover carried out a move"
    assert engine.mug_at == "bed 1", engine.mug_at
    assert mover.made[0] == ("mug 1", "desk 1", "bed 1"), mover.made
    assert engine.held == [] and mover.returned == 0, "it placed the object, it did not return it"
    assert "drawer 1" not in mover.usable(), "a closed receptacle is never a source or target"

    def blocked_truth(engine, holder=truth.HELD_BY):
        return [Triple("key 1", "inReceptacle", "drawer 1"),
                Triple("drawer 1", "opened", "False"),
                Triple("bed 1", "opened", "False"),
                Triple("mug 1", "inReceptacle", "desk 1")]

    cornered_engine = MovingEngine()
    cornered = MultiAgentAlfWorld(AlfWorldConfig(), rounds=4, local_epochs=4,
                                  engine=cornered_engine)
    stuck = AlfWorldMover(cornered_engine, moves=1, seed=1, read=blocked_truth)
    for _ in range(12):
        action = stuck.decide(cornered.observe(EXECUTOR), "", {})
        if action is None or not cornered.act(EXECUTOR, action):
            break
    assert stuck.usable() == ["desk 1"], stuck.usable()
    assert not stuck.made and stuck.returned == 1, (stuck.made, stuck.returned)
    assert cornered_engine.held == [], "with nowhere to go it put the object back"

    import networkx as nx

    from ash.envs.agentsnet.env import COMMITTER, EnvConfig
    from ash.envs.agentsnet.tasks.matching import MatchingEnv
    from ash.envs.agentsnet.tasks.vertex_cover import VertexCoverEnv

    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, dict(zip(graph.nodes, "ABCD", strict=True)), "name")

    cover = VertexCoverEnv(EnvConfig(task="vertex_cover"), rounds=3, local_epochs=4, graph=graph)
    paying = GraphCommitter(cover, change="low", seed=0)
    grazing = GraphScout(cover.nodes, seed=0)
    for _ in range(8):
        action = grazing.decide(cover.observe(SCOUT), "", {})
        if action is not None:
            cover.act(SCOUT, action)
    assert sorted(grazing.inspected) == sorted(cover.nodes), "every node is inspected once"
    for _ in range(12):
        action = paying.decide(cover.observe(COMMITTER), "", {})
        if action is None:
            break
        cover.act(COMMITTER, action)
    assert set(cover.answers.values()) <= {YES, NO} and None not in cover.answers.values(), \
        "the greedy cover answers every node"
    assert cover.score() == 1.0, cover.answers

    pairs = MatchingEnv(EnvConfig(task="matching"), rounds=3, local_epochs=4, graph=graph)
    matching = GraphCommitter(pairs, change="low", seed=0)
    for _ in range(12):
        action = matching.decide(pairs.observe(COMMITTER), "", {})
        if action is None:
            break
        pairs.act(COMMITTER, action)
    assert pairs.answers["A"] == "B" and pairs.answers["B"] == "A", pairs.answers
    assert pairs.answers["C"] == "D" and pairs.answers["D"] == "C", pairs.answers
    assert pairs.score() == 1.0, pairs.answers

    revising = GraphCommitter(cover, change="high", seed=0, revise_from=3)
    revising.round = 3
    cover.answers = dict.fromkeys(cover.nodes, YES)
    action = revising.decide(cover.observe(COMMITTER), "", {})
    assert action is not None and action["to"] in (YES, NO), action
    assert revising.revised, "from round three it revises an answer"
    revising.round = 0
    assert revising.decide(cover.observe(COMMITTER), "", {}) is None, \
        "before round three it settles for nothing more"
    print("policies demo ok: the scout visits every receptacle once and opens what is closed, "
          "the mover rearranges through usable receptacles only, the graph scout inspects each "
          "node once, and the committer solves both tasks by reading the true graph")


if __name__ == "__main__":
    demo()
