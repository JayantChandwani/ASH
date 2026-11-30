"""Compare retrievers offline on the recorded consistency episodes. No model.

    conda run -n qmul python -m experiments.retrieval_check --dataset alfworld

Each episode is replayed into ``OursMemory`` round by round. At every recorded step the
store that step's agent would search is rebuilt the way ``GlobalAlignmentSharing.sync``
builds it, keeping only the facts some *other* agent supports, and the query is the
recorded terms.

What is asked is the **task-focused** need: for ALFWorld, the reachable true state of the
objects and receptacles named in the episode's task line, minus whatever the current
observation already states. AgentsNet is a plumbing check only.

Limit, and it is in the output: scripted agents write no goal, so goal words are never
tested here. Development only, tuning episodes only; the RQ2 result is the live pilot.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from ash.global_alignment import relations
from ash.global_alignment.lookup import LookupRetriever
from ash.global_alignment.ppr import PPRRetriever
from ash.global_alignment.typed_ppr import TypedPPRRetriever
from ash.kg import KGStore, Triple
from ash.retrieval import Retriever
from experiments.memory import Upload
from experiments.memory.ours import OursMemory

DATA = Path("data/consistency")
OUT = Path("outputs/retrieval_check")
KS = (1, 2, 4, 8)
LOCATION = ("inReceptacle", "inReceptacleObject", "holds")


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"cannot read {path}: {err}") from err


def tokens_in(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if not word.isdigit()}


def named_in(text: str, name: str) -> bool:
    return bool(tokens_in(name) & tokens_in(text))


def needed_facts(dataset: str, task: str, observation: str, terms: set[str],
                 reachable: set[Triple]) -> set[Triple]:
    if dataset != "alfworld":
        return {fact for fact in reachable
                if fact.predicate == "CONNECTED_TO"
                and (named_in(" ".join(terms), fact.subject)
                     or named_in(" ".join(terms), fact.object))}
    wanted = set()
    for fact in reachable:
        stated = named_in(observation, fact.subject) and named_in(observation, fact.object)
        if stated:
            continue
        if fact.predicate in LOCATION:
            if named_in(task, fact.subject):
                wanted.add(fact)
        elif fact.predicate == "opened" and named_in(task, fact.subject):
            wanted.add(fact)
    return wanted


def role_store(memory: OursMemory, role: str) -> KGStore:
    view = memory.server.snapshot()
    labels = {node["id"]: node["label"] for node in view["nodes"]}
    return KGStore([Triple(labels[edge["source"]], edge["relation"], labels[edge["target"]])
                    for edge in view["edges"] if set(edge["sources"]) - {role}])


def retrievers(store: KGStore, relations_: tuple) -> dict[str, Retriever[Triple]]:
    return {
        "lookup": LookupRetriever(store),
        "ppr": PPRRetriever(store),
        "typed_ppr": TypedPPRRetriever(store, relations_),
    }


def score_step(found: list[Triple], needed: set[Triple], truth: set[Triple]) -> dict:
    ranks = [position + 1 for position, fact in enumerate(found) if fact in needed]
    row: dict[str, float] = {"mrr": 1.0 / min(ranks) if ranks else 0.0}
    for k in KS:
        row[f"recall@{k}"] = (len(needed & set(found[:k])) / len(needed)) if needed else 0.0
    top = found[:8]
    row["precision"] = (sum(1 for fact in top if fact in truth) / len(top)) if top else 0.0
    row["chars"] = float(sum(len(str(fact)) for fact in top))
    return row


def run_episode(scenario: dict, facts: list[dict], relations_: tuple, dataset: str) -> dict:
    truth = [{Triple(*t) for t in entry["truth"]} for entry in scenario["rounds"]]
    uploads = [Upload(item["agent"], Triple(item["subject"], item["relation"], item["object"]),
                      item["round_seen"]) for item in facts]
    memory = OursMemory(relations_)
    stated: set[Triple] = set()
    rows: dict[str, list[dict]] = {}
    skipped = 0
    for round_id in range(len(truth)):
        fresh = [upload for upload in uploads if upload.round_seen == round_id]
        memory.apply(round_id, fresh)
        stated |= {upload.fact for upload in fresh}
        reachable = truth[round_id] & stated
        for step in scenario["steps"]:
            if step["round"] != round_id:
                continue
            observation = step["observation"]
            want = needed_facts(dataset, observation.get("task", ""),
                                observation.get("observation", ""),
                                set(observation.get("terms", [])), reachable)
            if not want:
                skipped += 1
                continue
            store = role_store(memory, step["agent"])
            for name, retriever in retrievers(store, relations_).items():
                rows.setdefault(name, []).append(
                    score_step(retriever.retrieve(sorted(observation.get("terms", [])), 8),
                               want, truth[round_id]))
    return {name: {metric: mean(item[metric] for item in items) for metric in items[0]}
            | {"steps": len(items)}
            for name, items in rows.items()} | {"_skipped": {"steps": skipped}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="alfworld", choices=["alfworld", "agentsnet"])
    parser.add_argument("--change", default="high", choices=["low", "high"])
    parser.add_argument("--split", default="tune", choices=["tune", "eval"])
    parser.add_argument("--extractor", default="rules", choices=["rules", "llm"])
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        demo()
        return
    table = relations.load(args.dataset)
    found = []
    for scenario_path in sorted(DATA.glob(f"*_{args.change}_{args.split}.json")):
        if not scenario_path.stem.startswith(args.dataset):
            continue
        facts_path = scenario_path.with_name(f"{scenario_path.stem}_facts_{args.extractor}.json")
        if facts_path.is_file():
            found.append((scenario_path, facts_path))
    found = found[:args.episodes] if args.episodes else found
    if not found:
        raise SystemExit(f"no recorded episodes for {args.dataset} {args.change} {args.split}")
    collected: dict[str, list[dict]] = {}
    skipped = 0
    for scenario_path, facts_path in found:
        result = run_episode(load_json(scenario_path), load_json(facts_path), table,
                             args.dataset)
        skipped += result.pop("_skipped")["steps"]
        for name, row in result.items():
            collected.setdefault(name, []).append(row)
    summary = {name: {metric: mean(row[metric] for row in items) for metric in items[0]}
               for name, items in collected.items()}
    payload = {"flags": {"dataset": args.dataset, "change": args.change,
                         "split": args.split, "extractor": args.extractor, "ks": list(KS),
                         "episodes": len(found)},
               "episodes": [path.stem for path, _ in found],
               "steps_scored": summary.get("lookup", {}).get("steps", 0),
               "steps_without_need": skipped,
               "limit": "scripted agents write no goal, so goal words are not tested",
               "results": summary}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.dataset}_{args.change}_{args.split}.json").write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"{len(found)} episodes, {summary.get('lookup', {}).get('steps', 0)} steps scored, "
          f"{skipped} with nothing needed")
    header = f"{'retriever':<12}{'MRR':>7}" + "".join(f"{'r@' + str(k):>7}" for k in KS)
    print(header + f"{'chars':>8}   precision")
    for name, row in sorted(summary.items(), key=lambda item: -item[1]["mrr"]):
        line = f"{name:<12}{row['mrr']:>7.3f}" + "".join(f"{row['recall@' + str(k)]:>7.3f}"
                                                         for k in KS)
        print(line + f"{row['chars']:>8.0f}   {row['precision']:.3f}")


def demo():
    table = relations.load("alfworld")
    mug = Triple("mug 1", "inReceptacle", "desk 1")
    intruder = Triple("thing 1", "inReceptacle", "desk 1")
    drawer = Triple("drawer 1", "opened", "False")
    truth = {mug, intruder, drawer}

    assert needed_facts("alfworld", "put some mug in desk", "", set(), truth) == {mug}, \
        "only what the task line names, and only what is true"
    assert needed_facts("alfworld", "put some mug in desk", "On the desk 1, you see a mug 1.",
                        set(), truth) == set(), "already stated in the observation"
    assert needed_facts("alfworld", "cool some mug", "", set(), truth) == {mug}
    assert drawer in needed_facts("alfworld", "open the drawer", "", set(), truth), \
        "a receptacle's opened state is part of the need"
    assert needed_facts("alfworld", "put some apple in fridge", "", set(), truth) == set(), \
        "nothing true about an object the task does not name"

    edges = {Triple("n0", "CONNECTED_TO", "n1"), Triple("n2", "CONNECTED_TO", "n3")}
    assert needed_facts("agentsnet", "", "", {"n0"}, edges) == {
        Triple("n0", "CONNECTED_TO", "n1")}

    row = score_step([mug, intruder], {mug}, truth)
    assert row["mrr"] == 1.0 and row["recall@1"] == 1.0 and row["precision"] == 1.0, row
    assert score_step([intruder, mug], {mug}, truth)["mrr"] == 0.5
    assert score_step([intruder, intruder], {mug}, truth)["mrr"] == 0.0
    assert score_step([intruder], {mug}, truth)["recall@8"] == 0.0
    assert score_step([mug], {mug, drawer}, truth)["recall@8"] == 0.5
    assert score_step([], set(), truth)["mrr"] == 0.0

    store = KGStore([mug, intruder])
    for name, retriever in retrievers(store, table).items():
        assert all(isinstance(fact, Triple) for fact in retriever.retrieve(["mug"], 8)), name
    memory = OursMemory(table)
    memory.apply(0, [Upload("scout", mug, 0)])
    assert role_store(memory, "scout").triples == [], "no echo"
    assert role_store(memory, "executor").triples == [mug]

    print("retrieval_check demo ok: the task-focused need, recall at four cut-offs, MRR, "
          "and typed PPR against untyped PPR and lookup")


if __name__ == "__main__":
    main()
