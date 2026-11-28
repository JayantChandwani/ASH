from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

GRIDS = {"alfworld": "alfworld", "matching": "agentsnet", "vertex_cover": "agentsnet",
         "webshop": "webshop"}
ARM = "global_alignment:rules"
VERSION = 1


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


def export(logs: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": VERSION, "arm": ARM, "files": {}}
    for grid, schema in GRIDS.items():
        folder = logs / grid
        paths = sorted((folder / "kg").glob(f"*_{ARM}.jsonl"))
        if not paths:
            raise SystemExit(f"no {ARM} logs in {folder / 'kg'}")
        protocol = folder / "protocol.json"
        episodes = [episode(p) for p in paths]
        target = out / f"{grid}.json"
        target.write_text(json.dumps({
            "version": VERSION, "dataset": grid, "schema": schema, "arm": ARM,
            "source": str(folder), "protocol_sha256": digest(protocol) if protocol.is_file() else None,
            "episodes": episodes}, indent=1) + "\n")
        facts = sum(len(f) for e in episodes for f in e["agents"].values())
        manifest["files"][target.name] = {"sha256": digest(target), "episodes": len(episodes),
                                          "facts": facts}
        print(f"{target}: {len(episodes)} episodes, {facts} facts")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export each agent's own facts from the paper grid's rules-extractor "
                    "runs into versioned files for the alignment test.")
    parser.add_argument("--logs", type=Path, default=Path.home() / "QMUL/outputs/paper/rq1")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/alignment")
    args = parser.parse_args()
    export(args.logs, args.out)


if __name__ == "__main__":
    main()
