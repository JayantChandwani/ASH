from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

LOGGED = {"alfworld": "alfworld", "matching": "agentsnet", "vertex_cover": "agentsnet"}
GRIDS = (*LOGGED, "webshop")
ARM = "global_alignment:rules"
VERSION = 2
FILLER = frozenset({"find", "me", "i", "need", "want", "a", "an", "the", "with", "and", "for"})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode(path: Path) -> dict:
    first_seen: dict[str, dict[tuple[str, str, str], int]] = {}
    try:
        rounds = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"cannot read {path}: {err}") from err
    for record in rounds:
        for agent, graph in record["graphs"].items():
            if agent == "global":
                continue
            seen = first_seen.setdefault(agent, {})
            for edge in graph["edges"]:
                seen.setdefault((edge["source"], edge["relation"], edge["target"]),
                                record["round"])
    return {"id": path.name.removesuffix(f"_{ARM}.jsonl"),
            "rounds": len(rounds),
            "agents": {agent: [{"subject": s, "relation": r, "object": o, "round": rd}
                               for (s, r, o), rd in facts.items()]
                       for agent, facts in first_seen.items()}}


def search_words(goal: str, limit: int = 6) -> str:
    words = [w for w in re.findall(r"[a-z0-9'&-]+", goal.lower()) if w not in FILLER]
    return " ".join(words[:limit])


def note(env, seen: dict, role: str, rd: int) -> None:
    from ash.envs.webshop.extractor import read_observation

    for t in read_observation(env.observe(role)):
        seen[role].setdefault((t.subject, t.predicate, t.object), rd)


def webshop_episodes(goals: list[int], opens: int) -> list[dict]:
    from ash.envs.webshop.env import (
        BUYER,
        PREV,
        SEARCHER,
        WAIT,
        WebShopConfig,
        WebShopEngine,
        WebShopEnv,
    )

    engine = WebShopEngine(WebShopConfig())
    episodes = []
    for goal in goals:
        env = WebShopEnv(WebShopConfig(goal_index=goal), rounds=opens + 1, local_epochs=2,
                         engine=engine)
        seen: dict[str, dict[tuple[str, str, str], int]] = {SEARCHER: {}, BUYER: {}}
        note(env, seen, SEARCHER, 0)
        env.act(SEARCHER, {"action": f"search[{search_words(env.goal_text)}]"})
        note(env, seen, SEARCHER, 0)
        listed = [a for a in env.observe(BUYER)["actions"] if a != WAIT][:opens]
        for rd, product in enumerate(listed):
            env.act(BUYER, {"action": product})
            note(env, seen, BUYER, rd)
            env.act(BUYER, {"action": PREV})
        episodes.append({"id": f"goal_{goal}", "rounds": len(listed),
                         "agents": {role: [{"subject": s, "relation": r, "object": o, "round": rd}
                                           for (s, r, o), rd in facts.items()]
                                    for role, facts in seen.items()}})
    return episodes


def commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def export(logs: Path, out: Path, grids: list[str], goals: list[int], opens: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    except json.JSONDecodeError as err:
        raise SystemExit(f"cannot read {manifest_path}: {err}") from err
    manifest = {"version": VERSION, "files": manifest.get("files", {})}
    for grid in grids:
        if grid == "webshop":
            episodes = webshop_episodes(goals, opens)
            header = {"schema": "webshop", "arm": "scripted searcher and buyer, rules extractor",
                      "source": f"WebShop goals {goals[0]}-{goals[-1]}, top {opens} results opened",
                      "commit": commit()}
        else:
            folder = logs / grid
            paths = sorted((folder / "kg").glob(f"*_{ARM}.jsonl"))
            if not paths:
                raise SystemExit(f"no {ARM} logs in {folder / 'kg'}")
            protocol = folder / "protocol.json"
            episodes = [episode(p) for p in paths]
            header = {"schema": LOGGED[grid], "arm": ARM, "source": str(folder),
                      "protocol_sha256": digest(protocol) if protocol.is_file() else None}
        target = out / f"{grid}.json"
        target.write_text(json.dumps({"version": VERSION, "dataset": grid, **header,
                                      "episodes": episodes}, indent=1) + "\n")
        facts = sum(len(f) for e in episodes for f in e["agents"].values())
        manifest["files"][target.name] = {"sha256": digest(target), "episodes": len(episodes),
                                          "facts": facts}
        print(f"{target}: {len(episodes)} episodes, {facts} facts")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export each agent's own facts into versioned files for the alignment "
                    "test: AgentsNet and ALFWorld from the paper grid's rules-extractor "
                    "runs, WebShop from scripted searcher and buyer episodes.")
    parser.add_argument("--logs", type=Path, default=Path.home() / "QMUL/outputs/paper/rq1")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/alignment")
    parser.add_argument("--grids", default=",".join(GRIDS),
                        help=f"comma list from {GRIDS}; other files and manifest entries stay")
    parser.add_argument("--webshop-goals", default="0-99", help="first-last, inclusive")
    parser.add_argument("--webshop-opens", type=int, default=5,
                        help="results the scripted buyer opens per goal")
    args = parser.parse_args()
    grids = [g for g in args.grids.split(",") if g]
    unknown = set(grids) - set(GRIDS)
    if unknown:
        raise SystemExit(f"unknown grids {sorted(unknown)}; choose from {GRIDS}")
    first, _, last = args.webshop_goals.partition("-")
    goals = list(range(int(first), int(last or first) + 1))
    export(args.logs, args.out, grids, goals, args.webshop_opens)


if __name__ == "__main__":
    main()
