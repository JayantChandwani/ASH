from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from ash.alfworld.env import (
    PROMPTS,
    ROLES,
    SCOUT,
    SOLO,
    SOLO_PROMPT,
    STOPWORDS,
    AlfWorldConfig,
    commands_for,
    task_line,
)
from ash.probes import UNKNOWN, Question

CARRIED = "carried"


class SyncError(RuntimeError):
    pass


class AlfWorldEngine:

    def __init__(self, cfg: AlfWorldConfig):
        from alfworld.agents.environment import get_environment

        path = Path(cfg.config_path)
        if not path.is_file():
            raise FileNotFoundError(f"ALFWorld config not found: {path}")
        config = yaml.safe_load(path.read_text())
        config["general"]["use_cuda"] = False
        env = get_environment(config["env"]["type"])(config, train_eval=cfg.train_eval)
        self._env = env.init_env(batch_size=1)
        limit = self.limit()
        if limit is not None:
            limit.max_episode_steps = cfg.episode_steps

    def _game(self) -> Any:
        node = getattr(self._env, "batch_env", self._env)
        envs = getattr(node, "envs", None)
        return envs[0] if envs else node

    def reset(self):
        return self._env.reset()

    def step(self, command: str):
        return self._env.step([command])

    def limit(self) -> Any:
        node = self._game()
        while node is not None:
            if type(node).__name__ == "Limit":
                return node
            node = getattr(node, "_wrapped_env", None)
        return None

    def _state(self) -> dict:
        return self._game().state

    def _facts(self) -> list:
        return self._state()["_facts"]

    def _names(self) -> dict:
        return self._state()["_entity_infos"]

    def position(self) -> str | None:
        for fact in self._facts():
            if str(fact).startswith("atlocation(agent1"):
                return fact.arguments[1].name
        return None

    def _human(self, variable) -> str:
        info = self._names().get(variable.name)
        return str(info) if info is not None else variable.name

    def objects(self) -> list[str]:
        return sorted({self._human(f.arguments[0]) for f in self._facts()
                       if str(f).startswith("pickupable(")})

    def receptacles(self) -> list[str]:
        return sorted({self._human(f.arguments[0]) for f in self._facts()
                       if str(f).startswith("receptacletype(")})

    def containers(self) -> list[str]:
        return sorted({self._human(f.arguments[0]) for f in self._facts()
                       if str(f).startswith("isreceptacleobject(")})

    def location_of(self, name: str) -> str | None:
        for fact in self._facts():
            head = str(fact)
            if head.startswith(("inreceptacle(", "inreceptacleobject(")):
                if self._human(fact.arguments[0]) == name:
                    return self._human(fact.arguments[1])
            elif head.startswith("holds(") and any(
                    self._human(a) == name for a in fact.arguments):
                return CARRIED
        return None

    def loc_of(self, name: str) -> str | None:
        for fact in self._facts():
            if str(fact).startswith("receptacleatlocation"):
                receptacle, loc = fact.arguments
                if self._human(receptacle) == name:
                    return loc.name
        return None

    def receptacle_at(self, loc: str) -> str | None:
        names = self._names()
        for fact in self._facts():
            if str(fact).startswith("receptacleatlocation"):
                receptacle, location = fact.arguments
                if location.name == loc:
                    return names.get(receptacle.name, receptacle.name)
        return None


class MultiAgentAlfWorld:

    def __init__(self, cfg: AlfWorldConfig | None = None, rounds: int = 1,
                 local_epochs: int = 1, engine=None, roles=None):
        self.cfg = cfg or AlfWorldConfig()
        self.rounds = rounds
        self.roles = tuple(roles) if roles is not None else (
            ROLES if self.cfg.split else (SOLO,))
        self.local_epochs = local_epochs if self.cfg.split else local_epochs * len(ROLES)
        self.budget = rounds * self.local_epochs
        self.step_cap = self.budget * len(self.roles)
        offered = dict(PROMPTS)
        self.prompts = offered if self.cfg.split else {SOLO: SOLO_PROMPT}
        self.used = dict.fromkeys(self.roles, 0)
        self.positions: dict[str, str | None] = dict.fromkeys(self.roles)
        self.rejected = 0
        self.syncs = 0
        self.engine_steps = 0
        self.steps = 0
        self.won = False
        self.done = False
        self.task = ""
        self.observation = ""
        self.commands: list[str] = []
        self.seen_objects: set[str] = set()
        self._objects: list[str] | None = None
        self._probe_objects: list[str] = []
        self.engine = engine if engine is not None else AlfWorldEngine(self.cfg)
        for _ in range(self.cfg.game_index + 1):
            self.reset()

    def _step_internal(self, command: str, quiet: bool = False) -> None:
        obs, _scores, dones, infos = self.engine.step(command)
        self.engine_steps += 1
        self._uncount()
        text = obs[0]
        self.observation = re.sub(r"^You arrive at ", "You are at ", text) if quiet else text
        self._note_seen(self.observation)
        self.commands = list(infos["admissible_commands"][0])
        self.done = bool(dones[0])

    def reset(self) -> str:
        self._objects = None
        self.seen_objects = set()
        obs, infos = self.engine.reset()
        self.observation = obs[0]
        self._note_seen(self.observation)
        self.commands = list(infos["admissible_commands"][0])
        self.won = bool(infos["won"][0])
        self.task = task_line(self.observation)
        self.steps = 0
        self.done = False
        home = next((c[len("go to "):] for c in self.commands if c.startswith("go to ")), None)
        if home is not None:
            self._step_internal(f"go to {home}", quiet=True)
        self.positions = dict.fromkeys(self.roles, home)
        return self.observation

    def _uncount(self) -> None:
        limit: Any = self.engine.limit()
        count = limit.nb_steps if limit is not None else None
        if limit is not None and isinstance(count, int) and count > 0:
            limit.nb_steps = count - 1
        self.syncs += 1

    def _sync(self, agent: str) -> None:
        target = self.positions[agent]
        if target is None or self.done:
            return
        wanted = self.engine.loc_of(target)
        if wanted is None:
            raise SyncError(f"{agent}: {target!r} is not a receptacle in this world")
        if wanted == self.engine.position():
            return
        command = f"go to {target}"
        if command not in self.commands:
            raise SyncError(f"{agent}: {command!r} is not admissible; "
                            f"have {self.commands[:6]}")
        self._step_internal(command, quiet=True)
        landed = self.engine.position()
        if landed != wanted:
            raise SyncError(f"{agent}: sync to {target!r} landed at {landed!r}, "
                            f"expected {wanted!r}")

    def terms(self) -> list[str]:
        text = f"{self.task} {self.observation}".lower()
        words = re.findall(r"[a-z]{3,}", text)
        return list(dict.fromkeys(w for w in words if w not in STOPWORDS))

    def remaining(self, agent: str) -> int:
        return self.budget - self.used[agent]

    def _commands_for(self, agent: str) -> list[str]:
        return commands_for(agent, self.commands)

    def _object_names(self) -> list[str]:
        if self._objects is None:
            self._objects = self.engine.objects()
        return self._objects

    def _note_seen(self, text: str) -> None:
        self.seen_objects.update(o for o in self._object_names()
                                 if re.search(rf"(?<!\w){re.escape(o)}(?!\w)", text))

    def prepare_probes(self, seed: int, count: int = 64) -> None:
        rng = random.Random(seed)
        names = list(self._object_names())
        rng.shuffle(names)
        self._probe_objects = names[:count]

    def probe(self, index: int) -> Question | None:
        if not self._probe_objects:
            return None
        name = self._probe_objects[index % len(self._probe_objects)]
        options = tuple(sorted((set(self.engine.receptacles())
                                | set(self.engine.containers())
                                | {CARRIED, UNKNOWN}) - {name}))
        answer = self.engine.location_of(name)
        if answer is None or answer not in options:
            return None
        return Question(f"Where is {name}?", options, answer,
                        name in self.seen_objects)

    @property
    def probe_count(self) -> int:
        return len(self._probe_objects)

    def observe(self, agent: str) -> dict:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        self._sync(agent)
        return {"agent": agent, "terms": self.terms(), "task": self.task,
                "observation": self.observation,
                "commands": self._commands_for(agent)}

    def action_schema(self, agent: str) -> dict:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        self._sync(agent)
        commands = self._commands_for(agent) or ["look"]
        return {"type": "object",
                "properties": {"action": {"type": "string", "enum": commands}},
                "required": ["action"], "additionalProperties": False}

    def act(self, agent: str, action: Any) -> bool:
        if agent not in self.used or not isinstance(action, dict) \
                or self.used[agent] >= self.budget or self.done \
                or self.steps >= self.step_cap:
            self.rejected += 1
            return False
        command = action.get("action") if set(action) == {"action"} else None
        self._sync(agent)
        if command not in self._commands_for(agent):
            self.rejected += 1
            return False
        obs, _scores, dones, infos = self.engine.step(command)
        self.engine_steps += 1
        self.observation = obs[0]
        self._note_seen(self.observation)
        self.commands = list(infos["admissible_commands"][0])
        self.won = bool(infos["won"][0])
        self.done = bool(dones[0])
        self.steps += 1
        self.used[agent] += 1
        if command.startswith("go to "):
            self.positions[agent] = command[len("go to "):]
        return True

    def score(self) -> float:
        return 1.0 if self.won else 0.0

    def breakdown(self) -> dict:
        return {"won": float(self.won), "steps": self.steps,
                "steps_left": self.step_cap - self.steps,
                "syncs": self.syncs, "engine_steps": self.engine_steps,
                "budget_left": sum(self.remaining(role) for role in self.roles)}


@dataclass
class _Room:
    name: str
    receptacles: tuple[str, ...]


class FakeEngine:

    def __init__(self, rooms: tuple[_Room, ...] = ()):
        self.rooms = rooms or (_Room("loc 1", ("desk 1", "drawer 1")),
                               _Room("loc 2", ("bed 1",)))
        self._limit: Any = SimpleNamespace(nb_steps=0, max_episode_steps=50)
        self._reset()

    def _reset(self):
        self.loc = self.rooms[0].name
        self.at = "desk 1"
        self.held: list[str] = []
        self.on_desk = False
        self._limit.nb_steps = 0

    def _room(self, loc):
        return next(r for r in self.rooms if r.name == loc)

    def reset(self):
        self._reset()
        return (["You are in a room. You see a desk 1, a drawer 1. "
                 "Your task is to: put a mug in desk."],
                {"admissible_commands": [list(self._commands())], "won": [False]})

    def _commands(self):
        out = [f"go to {r}" for room in self.rooms for r in room.receptacles]
        if self.loc == "loc 1":
            out += ["take mug 1 from desk 1", "open drawer 1"]
        if "mug 1" in self.held:
            out += ["move mug 1 to desk 1"]
        return out

    def step(self, command):
        commands = command if isinstance(command, list) else [command]
        text = "Nothing happens."
        for cmd in commands:
            if cmd.startswith("go to "):
                target = cmd.replace("go to ", "")
                room = next((r for r in self.rooms if target in r.receptacles), None)
                if room is None:
                    text = f"You cannot see {target}."
                    continue
                self.loc, self.at = room.name, target
                text = f"You arrive at {target}. You see {', '.join(room.receptacles)}."
            elif cmd == "take mug 1 from desk 1" and self.loc == "loc 1":
                self.held.append("mug 1")
                text = "You pick up the mug 1."
            elif cmd == "move mug 1 to desk 1" and self.held:
                self.held.remove("mug 1")
                self.on_desk = True
                text = "You put the mug 1 on the desk 1."
            elif cmd == "open drawer 1" and self.at == "drawer 1":
                text = "You open the drawer 1. In it, you see a key 1."
            self._limit.nb_steps += 1
        return ([text], [0], [self.on_desk],
                {"admissible_commands": [list(self._commands())],
                 "won": [self.on_desk]})

    def limit(self):
        return self._limit

    def position(self):
        return self.loc

    def receptacle_at(self, loc):
        room = self._room(loc)
        return room.receptacles[0] if room.receptacles else None

    def loc_of(self, name):
        for room in self.rooms:
            if name in room.receptacles:
                return room.name
        return None

    def objects(self) -> list[str]:
        return ["key 1", "mug 1"]

    def receptacles(self) -> list[str]:
        return sorted(r for room in self.rooms for r in room.receptacles)

    def containers(self) -> list[str]:
        return ["drawer 1"]

    def location_of(self, name: str) -> str | None:
        if name in self.held:
            return CARRIED
        return {"mug 1": "desk 1", "key 1": "drawer 1"}.get(name)


def demo():
    engine = FakeEngine()
    env = MultiAgentAlfWorld(AlfWorldConfig(), rounds=2, local_epochs=2, engine=engine)
    assert env.roles == (SCOUT, "executor"), env.roles
    solo = MultiAgentAlfWorld(AlfWorldConfig(split=False), engine=FakeEngine())
    assert solo.prompts == {SOLO: SOLO_PROMPT} and "cannot" not in SOLO_PROMPT
    assert env.budget == 4, env.budget
    assert env.positions[SCOUT] == env.positions["executor"] == "desk 1"
    assert env.task == "put a mug in desk", env.task

    scout = env.observe(SCOUT)
    assert "mug" in scout["terms"] and "desk" in scout["terms"], scout["terms"]
    assert any(c.startswith("open") for c in scout["commands"]), scout["commands"]

    assert env.act(SCOUT, {"action": "go to bed 1"})
    assert env.positions[SCOUT] == "bed 1", env.positions
    assert env.positions["executor"] == "desk 1", "the executor did not move"

    seen = env.observe("executor")
    assert "desk 1" in seen["observation"], seen["observation"]
    assert env.positions["executor"] == "desk 1"
    assert any(c.startswith("take mug") for c in seen["commands"]), seen["commands"]

    assert env.syncs >= 1, "the other agent had to be synced back to its own room"
    assert env.used[SCOUT] == 1 and env.used["executor"] == 0

    assert env.act("executor", {"action": "take mug 1 from desk 1"})
    assert not env.act(SCOUT, {"action": "take mug 1 from desk 1"}), \
        "the scout cannot take, whatever its position"
    assert env.rejected == 1

    engine._limit.nb_steps = 7
    env.observe(SCOUT)
    env.observe("executor")
    assert engine._limit.nb_steps <= 7, "syncs must not inflate the episode clock"

    probed = MultiAgentAlfWorld(AlfWorldConfig(), rounds=1, local_epochs=4,
                                engine=FakeEngine())
    probed.prepare_probes(seed=3, count=8)
    asked = [q for q in (probed.probe(i) for i in range(2)) if q is not None]
    assert len(asked) == 2, "the fake house has two pickupable objects"
    assert all(UNKNOWN in q.options and CARRIED in q.options for q in asked)
    assert all(q.answer in q.options for q in asked), "a skipped question never reaches an agent"
    assert not any(q.seen for q in asked), "nothing has been seen yet"
    assert "mug 1" not in probed.seen_objects
    assert probed.act("executor", {"action": "take mug 1 from desk 1"})
    assert "mug 1" in probed.seen_objects, "an object named in an observation counts as seen"
    again = [q for q in (probed.probe(i) for i in range(2)) if q is not None]
    seen_texts = [q.text for q in again if q.seen]
    assert any(t.startswith("Where is mug") for t in seen_texts), seen_texts
    answers = [q.answer for q in again]
    assert any(a.startswith(CARRIED) for a in answers), "a carried object answers carried"

    bounded = MultiAgentAlfWorld(AlfWorldConfig(), rounds=1, local_epochs=4,
                                 engine=FakeEngine())
    bounded._note_seen("On the shelf 1, you see a mug 10.")
    assert "mug 1" not in bounded.seen_objects, "mug 10 is not mug 1"
    bounded._note_seen("On the shelf 1, you see a mug 1, and a key 1.")
    assert {"mug 1", "key 1"} <= bounded.seen_objects
    bounded.engine.containers = lambda: ["drawer 1", "mug 1"]
    bounded.prepare_probes(seed=3, count=8)
    asked_mug = [q for q in (bounded.probe(i) for i in range(2)) if q]
    mug = next(q for q in asked_mug if q.text.endswith("mug 1?"))
    assert "mug 1" not in mug.options, "an object is never offered as its own location"
    print("multi-agent alfworld demo ok: per-agent positions, engine-synced views, "
          "role-filtered commands, and syncs do not inflate the episode clock")


if __name__ == "__main__":
    demo()
