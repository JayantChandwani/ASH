from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from ash.envs.alfworld.env import (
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
from ash.probes import UNKNOWN, Question, lines_naming, pick

CARRIED = "carried"


NOTHING = "Nothing happens"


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
        self.engine_at: str | None = None
        self.seen_objects: set[str] = set()
        self.seen_by: dict[str, set[str]] = {role: set() for role in self.roles}
        self._shared_objects: set[str] = set()
        self._objects: list[str] | None = None
        self._probe_objects: list[str] = []
        self._probe_seed = 0
        self.engine = engine if engine is not None else AlfWorldEngine(self.cfg)
        for _ in range(self.cfg.game_index + 1):
            self.reset()

    def _step_internal(self, command: str, quiet: bool = False,
                       viewers: tuple[str, ...] = ()) -> None:
        obs, _scores, dones, infos = self.engine.step(command)
        self.engine_steps += 1
        self._uncount()
        text = obs[0]
        self._track(command, text)
        self.observation = re.sub(r"^You arrive at ", "You are at ", text) if quiet else text
        self._note_seen(self.observation, viewers)
        self.commands = list(infos["admissible_commands"][0])
        self.done = bool(dones[0])

    def reset(self) -> str:
        self._objects = None
        self.seen_objects = set()
        self.seen_by = {role: set() for role in self.roles}
        self._shared_objects = set()
        obs, infos = self.engine.reset()
        self.engine_at = None
        self.observation = obs[0]
        self._note_seen(self.observation, self.roles)
        self.commands = list(infos["admissible_commands"][0])
        self.won = bool(infos["won"][0])
        self.task = task_line(self.observation)
        self.steps = 0
        self.done = False
        home = next((c[len("go to "):] for c in self.commands if c.startswith("go to ")), None)
        if home is not None:
            self._step_internal(f"go to {home}", quiet=True, viewers=self.roles)
        self.positions = dict.fromkeys(self.roles, home)
        return self.observation

    def _uncount(self) -> None:
        limit: Any = self.engine.limit()
        count = limit.nb_steps if limit is not None else None
        if limit is not None and isinstance(count, int) and count > 0:
            limit.nb_steps = count - 1
        self.syncs += 1

    def _track(self, command: str, text: str) -> None:
        if command.startswith("go to ") and not text.startswith(NOTHING):
            self.engine_at = command[len("go to "):]

    def _leave_spot(self, target: str) -> None:
        here = self.engine.loc_of(target)
        if target == self.engine_at or here != self.engine.position():
            return
        elsewhere = next((r for r in sorted(self.engine.receptacles())
                          if self.engine.loc_of(r) != here), None)
        if elsewhere is None or f"go to {elsewhere}" not in self.commands:
            raise SyncError(f"no receptacle away from {target!r} to step out to")
        self._step_internal(f"go to {elsewhere}", quiet=True)

    def _sync(self, agent: str) -> None:
        target = self.positions[agent]
        if target is None or self.done or target == self.engine_at:
            return
        wanted = self.engine.loc_of(target)
        if wanted is None:
            raise SyncError(f"{agent}: {target!r} is not a receptacle in this world")
        self._leave_spot(target)
        command = f"go to {target}"
        if command not in self.commands:
            raise SyncError(f"{agent}: {command!r} is not admissible; "
                            f"have {self.commands[:6]}")
        self._step_internal(command, quiet=True, viewers=(agent,))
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

    def _note_seen(self, text: str, viewers: tuple[str, ...] = ()) -> None:
        named = {o for o in self._object_names()
                 if re.search(rf"(?<!\w){re.escape(o)}(?!\w)", text)}
        self.seen_objects.update(named)
        for viewer in viewers:
            self.seen_by.setdefault(viewer, set()).update(named)

    def mark_shared(self) -> None:
        self._shared_objects = set(self.seen_objects)

    def prepare_probes(self, seed: int) -> None:
        self._probe_seed = seed
        self._probe_objects = list(self._object_names())

    def _options(self, name: str) -> tuple[str, ...]:
        return tuple(sorted((set(self.engine.receptacles()) | set(self.engine.containers())
                             | {CARRIED, UNKNOWN}) - {name}))

    def probe(self, index: int, role: str | None = None) -> Question | None:
        known = (self.seen_objects if role is None
                 else self._shared_objects | self.seen_by.get(role, set()))
        located = {name: self.engine.location_of(name) for name in self._probe_objects}
        askable = [n for n, where in located.items() if where in self._options(n)]
        seen = [n for n in askable if n in known]
        chosen = pick([seen, seen, [n for n in askable if n not in known]], index,
                      self._probe_seed)
        if chosen is None:
            return None
        return Question(f"Where is {chosen}?", self._options(chosen), str(located[chosen]),
                        chosen in known, terms=(chosen,))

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
        if command.startswith("go to "):
            self._leave_spot(command[len("go to "):])
        obs, _scores, dones, infos = self.engine.step(command)
        self.engine_steps += 1
        self._track(command, obs[0])
        self.observation = obs[0]
        self._note_seen(self.observation, (agent,))
        self.commands = list(infos["admissible_commands"][0])
        self.won = bool(infos["won"][0])
        self.done = bool(dones[0])
        self.steps += 1
        self.used[agent] += 1
        if command.startswith("go to "):
            self.positions[agent] = command[len("go to "):]
        return True

    def evidence(self, question: Question, text: str) -> bool | None:
        if not question.terms or question.answer in (None, UNKNOWN):
            return None
        name = question.terms[0]
        if question.answer == CARRIED:
            return any(re.search(r"\b(holds|carrying|pick up|picked up)\b", line)
                       for line in lines_naming(text, name))
        return bool(lines_naming(text, name, question.answer))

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

    def __init__(self, rooms: tuple[_Room, ...] = (), strict: bool = False):
        self.rooms = rooms or (_Room("loc 1", ("desk 1", "drawer 1")),
                               _Room("loc 2", ("bed 1",)))
        self.strict = strict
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
        if self.strict:
            if self.at == "desk 1" and "mug 1" not in self.held and not self.on_desk:
                out.append("take mug 1 from desk 1")
            if self.at == "drawer 1":
                out.append("open drawer 1")
        elif self.loc == "loc 1":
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
                if self.strict and room.name == self.loc and target != self.at:
                    text = "Nothing happens."
                    self._limit.nb_steps += 1
                    continue
                self.loc, self.at = room.name, target
                text = f"You arrive at {target}. You see {', '.join(room.receptacles)}."
            elif cmd == "take mug 1 from desk 1" and self.loc == "loc 1" \
                    and (not self.strict or self.at == "desk 1"):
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
    probed.prepare_probes(seed=3)
    early = [probed.probe(i, SCOUT) for i in range(3)]
    assert all(q is not None and not q.seen for q in early), "nothing has been seen yet"
    assert all(q is not None and UNKNOWN in q.options and CARRIED in q.options for q in early)
    assert all(q is not None and q.answer in q.options for q in early)
    assert probed.act("executor", {"action": "take mug 1 from desk 1"})
    held = probed.probe(0, "executor")
    assert held is not None and held.seen and held.terms == ("mug 1",), \
        "the first two slots ask about a seen object"
    assert held.answer == CARRIED, "a carried object answers carried"
    assert "mug 1" not in held.options, "an object is never offered as its own location"
    scout_view = probed.probe(0, SCOUT)
    assert scout_view is not None and not scout_view.seen, "the scout has not, until it is shared"
    probed.mark_shared()
    shared = probed.probe(0, SCOUT)
    assert shared is not None and shared.seen and shared.terms == ("mug 1",)
    third = probed.probe(2, SCOUT)
    assert third is not None and not third.seen, "slot three asks about an unseen object"

    spot = FakeEngine(strict=True)
    same = MultiAgentAlfWorld(AlfWorldConfig(), rounds=2, local_epochs=4, engine=spot)
    assert spot.at == "desk 1" and same.engine_at == "desk 1"
    assert same.act(SCOUT, {"action": "go to drawer 1"}), \
        "a receptacle at the same spot is reached by stepping out and back"
    assert spot.at == "drawer 1" and same.engine_at == "drawer 1"
    assert "open drawer 1" in same.observe(SCOUT)["commands"]
    executor = same.observe("executor")
    assert spot.at == "desk 1", "the executor's receptacle, not just its room"
    assert "take mug 1 from desk 1" in executor["commands"], executor["commands"]
    assert same.act("executor", {"action": "take mug 1 from desk 1"})
    assert spot.held == ["mug 1"], "the take reached the engine, it did not silently fail"
    assert "open drawer 1" in same.observe(SCOUT)["commands"] and spot.at == "drawer 1"
    assert same.used == {SCOUT: 1, "executor": 1} and same.steps == 2, \
        "stepping out and back is a sync, not a step"
    assert spot._limit.nb_steps <= 2, "and it never uses up the episode clock"

    asker = MultiAgentAlfWorld(AlfWorldConfig(), rounds=1, local_epochs=4, engine=FakeEngine())
    asker.prepare_probes(seed=3)
    asked = asker.probe(0, SCOUT)
    assert asked is not None
    place = asker.engine.location_of(asked.terms[0])
    assert asker.evidence(asked, f"On the {place}, you see a {asked.terms[0]}."), place
    assert not asker.evidence(asked, "Nothing happens.")
    assert not asker.evidence(asked, f"You see a {asked.terms[0]}."), \
        "the location has to be named too"
    taker = MultiAgentAlfWorld(AlfWorldConfig(), rounds=1, local_epochs=4, engine=FakeEngine())
    taker.prepare_probes(seed=3)
    assert taker.act("executor", {"action": "take mug 1 from desk 1"})
    carried = taker.probe(0, "executor")
    assert carried is not None and carried.answer == CARRIED
    assert taker.evidence(carried, "You pick up the mug 1.")
    assert taker.evidence(carried, "(mug 1, holds, executor)"), "a held object, as a fact"
    assert not taker.evidence(carried, "On the desk 1, you see a mug 1.")
    assert not asker.evidence(asked, f"(mug 10, inReceptacle, {place})"), "mug 10 is not mug 1"
    assert not asker.evidence(asked, f"({asked.terms[0]}, isClean, True)\n(x 1, on, {place})"), \
        "the object and its place must be on one line"

    bounded = MultiAgentAlfWorld(AlfWorldConfig(), rounds=1, local_epochs=4,
                                 engine=FakeEngine())
    bounded._note_seen("On the shelf 1, you see a mug 10.")
    assert "mug 1" not in bounded.seen_objects, "mug 10 is not mug 1"
    bounded._note_seen("On the shelf 1, you see a mug 1, and a key 1.")
    assert {"mug 1", "key 1"} <= bounded.seen_objects
    print("multi-agent alfworld demo ok: per-agent positions, engine-synced views, "
          "two receptacles at one spot each reached for real, role-filtered commands, "
          "and syncs do not inflate the episode clock")


if __name__ == "__main__":
    demo()
