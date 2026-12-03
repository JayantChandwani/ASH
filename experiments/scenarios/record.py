"""Record scripted episodes and cache what each extractor would upload.

No agent model is involved: the policies in ``policies.py`` decide every action, so an
episode is the same on every machine and ``--change`` controls how much the world moves.

    conda run -n qmul python -m experiments.scenarios.record --dataset alfworld \\
        --change high --split tune

Two files are written per setting: ``<dataset>_<change>_<split>.json`` holds the
observations, the actions and the true state after each round; ``..._facts_<mode>.json``
holds what each agent's client actually sends at the end of every round, as
``{agent, round_seen, subject, relation, object}``: the extractor's output goes through
a real ``AlignmentClient``, so a value an agent replaced within a round (it saw the mug
on the desk, then took it) is never sent, exactly as in a live run. ``manifest.json`` records the
hashes and the git commit so a later replay can prove it used the same inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ash.config import load_config
from ash.envs.alfworld.env import AlfWorldConfig
from ash.envs.alfworld.multi import MultiAgentAlfWorld
from ash.extractor import ExtractorMode
from ash.global_alignment.client import AlignmentClient
from ash.kg import KGStore
from ash.runner import make_extractor, run_protocol
from experiments.scenarios import policies, truth

DATA = Path("data/consistency")
MODES = (ExtractorMode.rules, ExtractorMode.llm)
SPLITS = ("tune", "eval")
GRAPH_MODELS = ("ws", "ba", "dt")
GRAPH_SIZES = (8, 16)
GRAPH_TASKS = ("vertex_cover", "matching")
ALFWORLD_ROUNDS = 12
GRAPH_ROUNDS = 10
STEPS = 2


@dataclass(frozen=True)
class Setting:
    dataset: str
    change: str
    split: str
    index: int
    graph_model: str = ""
    graph_size: int = 0
    task: str = ""

    @property
    def name(self) -> str:
        parts = [self.dataset]
        if self.graph_model:
            parts += [self.graph_model, str(self.graph_size), self.task]
        return "_".join(parts + [str(self.index)])


def settings(dataset: str, change: str, split: str) -> list[Setting]:
    if dataset == "alfworld":
        count = 20 if split == "tune" else 60
        return [Setting(dataset, change, split, i) for i in range(count)]
    indices = [3] if split == "tune" else [0, 1, 2]
    return [Setting(dataset, change, split, i, model, size, task)
            for model in GRAPH_MODELS for size in GRAPH_SIZES
            for task in GRAPH_TASKS for i in indices]


def train_eval(split: str) -> str:
    return "eval_in_distribution" if split == "tune" else "eval_out_of_distribution"


def build_env(setting: Setting, engine: Any = None, graph: Any = None) -> Any:
    if setting.dataset == "alfworld":
        cfg = AlfWorldConfig(train_eval=train_eval(setting.split), game_index=setting.index)
        return MultiAgentAlfWorld(cfg, rounds=ALFWORLD_ROUNDS, local_epochs=STEPS, engine=engine)
    from ash.envs.agentsnet.env import EnvConfig
    from ash.envs.agentsnet.registry import make_env as make_graph_env
    cfg = EnvConfig(task=setting.task, graph_model=setting.graph_model,
                    graph_size=setting.graph_size, graph_index=setting.index)
    return make_graph_env(cfg, rounds=GRAPH_ROUNDS, local_epochs=STEPS, graph=graph)


def true_state(dataset: str, env: Any, read: Any = None) -> list[list[str]]:
    found = ((read or truth.alfworld)(env.engine) if dataset == "alfworld"
             else truth.agentsnet(env, env.inspected))
    return [[t.subject, t.predicate, t.object] for t in found]


class Recorder:
    """Stands in for a sharing layer: it keeps what the agents saw and did."""

    def __init__(self, roles: Any, dataset: str, policies_by_role: dict[str, Any],
                 env: Any, read: Any = None) -> None:
        self.roles = tuple(roles)
        self.dataset = dataset
        self.policies = policies_by_role
        self.env = env
        self.read = read
        self.round = 0
        self.steps: list[dict] = []
        self.rounds: list[dict] = []

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        self.round = round_id
        if role in self.policies:
            self.policies[role].round = round_id
        self.steps.append({"agent": role, "round": round_id,
                           "observation": observation, "action": action})

    def recall_items(self, role: str, terms: Any, k: int) -> list[str]:
        return []

    def recall(self, role: str, terms: Any, k: int) -> str:
        return ""

    def sync(self) -> dict:
        self.rounds.append({"round": self.round,
                            "truth": true_state(self.dataset, self.env, self.read)})
        return {"shared": 0, "local": {}, "upload": {}}

    def stores(self) -> dict:
        return {}


def run_episode(setting: Setting, engine: Any = None, graph: Any = None,
                read: Any = None) -> dict:
    env = build_env(setting, engine=engine, graph=graph)
    scripted = policies.make(setting.dataset, env, setting.change, seed=setting.index,
                             read=read or truth.alfworld)
    recorder = Recorder(env.roles, setting.dataset, scripted, env, read)
    run_protocol(env, scripted, recorder)
    return {"setting": {"dataset": setting.dataset, "change": setting.change,
                        "split": setting.split, "index": setting.index,
                        "graph_model": setting.graph_model,
                        "graph_size": setting.graph_size,
                        "task": setting.task},
            "roles": list(env.roles),
            "steps": recorder.steps,
            "rounds": recorder.rounds,
            "moved": [list(m) for p in scripted.values()
                      for m in getattr(p, "made", [])],
            "score": env.score()}


def extractor_for(dataset: str, mode: ExtractorMode) -> Any:
    cfg = load_config(dataset)
    cfg.extractor.mode = mode
    return make_extractor(cfg, {})


def _refuse(names: list[str]) -> Any:
    raise AssertionError("recording uses exact names and never embeds")


def _sent(client: AlignmentClient) -> list[dict]:
    payload = client.send()
    return [{"agent": client.name, "round_seen": seen, "subject": subject,
             "relation": client.relations[relation].name, "object": obj}
            for subject, relation, obj, seen in payload["asserted"]]


def extract(steps: list[dict], extractor: Any) -> list[dict]:
    clients: dict[str, AlignmentClient] = {}
    uploads: list[dict] = []
    current: int | None = None
    for step in steps:
        if current is not None and step["round"] != current:
            for client in clients.values():
                uploads += _sent(client)
        current = step["round"]
        agent = step["agent"]
        if agent not in clients:
            clients[agent] = AlignmentClient(agent, KGStore(), _refuse,
                                             relations=extractor.relations, exact_names=True)
        delta = extractor.observe(agent, step["round"], step["observation"],
                                  action=step["action"])
        clients[agent].record(delta.added, delta.removed, delta.round)
    for client in clients.values():
        uploads += _sent(client)
    return uploads


def fingerprint(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def write(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    return fingerprint(payload)


def merge_manifest(path: Path, entries: dict) -> None:
    existing: dict = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text())
        except json.JSONDecodeError:
            loaded = {}
        existing = loaded if isinstance(loaded, dict) else {}
    existing.setdefault("entries", {}).update(entries)
    existing["commit"] = git_commit()
    path.write_text(json.dumps(existing, indent=1, sort_keys=True) + "\n")


def record(dataset: str, change: str, split: str, episodes: int = 0,
           modes: tuple[ExtractorMode, ...] = MODES) -> dict:
    chosen = settings(dataset, change, split)
    if episodes:
        chosen = chosen[:episodes]
    entries: dict[str, dict] = {}
    for setting in chosen:
        scenario = run_episode(setting)
        stem = f"{setting.name}_{change}_{split}"
        entries[f"{stem}.json"] = {"hash": write(DATA / f"{stem}.json", scenario)}
        for mode in modes:
            uploads = extract(scenario["steps"], extractor_for(dataset, mode))
            entries[f"{stem}_facts_{mode.value}.json"] = {
                "hash": write(DATA / f"{stem}_facts_{mode.value}.json", uploads),
                "uploads": len(uploads)}
    merge_manifest(DATA / "manifest.json", entries)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="alfworld", choices=["alfworld", "agentsnet"])
    parser.add_argument("--change", default="high", choices=["low", "high"])
    parser.add_argument("--split", default="tune", choices=SPLITS)
    parser.add_argument("--episodes", type=int, default=0,
                        help="record only the first N settings, for a pilot")
    parser.add_argument("--extractor", default="rules,llm",
                        help="comma separated: rules, llm")
    parser.add_argument("--demo", action="store_true",
                        help="run the self-test instead of recording")
    args = parser.parse_args()
    if args.demo:
        demo()
        return
    modes = tuple(ExtractorMode(m) for m in args.extractor.split(",") if m)
    entries = record(args.dataset, args.change, args.split, args.episodes, modes)
    for name, entry in sorted(entries.items()):
        print(f"{name}  {entry['hash'][:12]}  {entry.get('uploads', '')}")


def demo():
    from ash.envs.alfworld.multi import FakeEngine
    from ash.kg import Triple

    class SpeakingEngine(FakeEngine):

        def step(self, command):
            cmd = command if isinstance(command, str) else command[0]
            text = "Nothing happens."
            if cmd.startswith("go to "):
                target = cmd[len("go to "):]
                room = next((r for r in self.rooms if target in r.receptacles), None)
                if room is not None:
                    self.loc, self.at = room.name, target
                    text = f"On the {target}, you see a mug 1."
            elif cmd.startswith("take mug 1 from "):
                self.held.append("mug 1")
                text = "You pick up the mug 1 from the desk 1."
            elif cmd.startswith("move mug 1 to ") and self.held:
                self.held.remove("mug 1")
                text = f"You move the mug 1 to the {cmd[len('move mug 1 to '):]}."
            elif cmd.startswith("open "):
                text = f"The {cmd[len('open '):]} is open. In it, you see a key 1."
            self._limit.nb_steps += 1
            return ([text], [0], [False],
                    {"admissible_commands": [list(self._commands())], "won": [False]})

    def fake_read(engine: Any, holder: str = truth.HELD_BY) -> list:
        return [Triple("mug 1", "inReceptacle", "desk 1"),
                Triple("drawer 1", "opened", "False")]

    setting = Setting("alfworld", "low", "tune", 0)
    first = run_episode(setting, engine=SpeakingEngine(), read=fake_read)
    second = run_episode(setting, engine=SpeakingEngine(), read=fake_read)
    assert fingerprint(first) == fingerprint(second), \
        "the same episode recorded twice is the same bytes"
    assert first["roles"] == ["scout", "executor"], first["roles"]
    assert len(first["rounds"]) == ALFWORLD_ROUNDS, len(first["rounds"])
    assert all("truth" in r for r in first["rounds"]), "the truth is kept every round"
    assert first["steps"], "every observation and action is kept"

    uploads = extract(first["steps"], extractor_for("alfworld", ExtractorMode.rules))
    assert uploads, "the rules extractor uploads something"
    assert all(set(u) == {"agent", "round_seen", "subject", "relation", "object"}
               for u in uploads), uploads[0]
    assert all(u["round_seen"] >= 0 for u in uploads)
    holder = [u for u in uploads if u["relation"] == "holds"]
    for held in holder:
        same_round = [u for u in uploads if u["agent"] == held["agent"]
                      and u["subject"] == held["subject"]
                      and u["round_seen"] == held["round_seen"]
                      and u["relation"] in ("inReceptacle", "inReceptacleObject")]
        assert not same_round, \
            "a place the agent replaced within the round is not sent next to the newer value"
    assert fingerprint(uploads) == fingerprint(
        extract(second["steps"], extractor_for("alfworld", ExtractorMode.rules))), \
        "extraction is deterministic too"

    graph_setting = Setting("agentsnet", "low", "tune", 3, "ws", 8, "vertex_cover")
    graph_episode = run_episode(graph_setting)
    assert graph_episode["roles"] == ["scout", "committer"]
    assert len(graph_episode["rounds"]) == GRAPH_ROUNDS
    first_truth = {tuple(t) for t in graph_episode["rounds"][-1]["truth"]}
    assert any(t[1] == "CONNECTED_TO" for t in first_truth), "edges reach the truth"
    assert any(t[1] == "HAS_STATE" for t in first_truth), "answers reach the truth"
    assert fingerprint(graph_episode) == fingerprint(run_episode(graph_setting)), \
        "the graph episode is scripted, so it repeats exactly"
    print("record demo ok: scripted episodes repeat byte for byte, the truth is kept per "
          "round, uploads carry the round seen, and both datasets record")


if __name__ == "__main__":
    main()
