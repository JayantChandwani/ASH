"""Replay recorded episodes through every update rule and score each store.

    conda run -n qmul python -m experiments.consistency_test --dataset alfworld \\
        --change high --timing late --extractor rules --rules ours,append_only

Every rule receives the same cached uploads, round by round; only the rule differs. After
each round a store is scored against the truth. The reference is the **reachable truth**:
the true facts that some upload has stated by then, counting delivery. A rule is never
blamed for something nobody told it, so every error left is a memory error.

`--timing late` delivers one agent's uploads `--late-by` rounds after they were seen,
keeping the round seen unchanged, which is what makes an old value arrive after a new one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from ash.global_alignment import relations as schema
from ash.kg import Triple
from experiments.memory import RULES, Upload, make_memory

DATA = Path("data/consistency")
OUT = Path("outputs/consistency_test")
METRICS = ("stale", "contradictions", "lost", "precision", "recall", "f1", "answerability")
BOOTSTRAP = 10_000


@dataclass
class Replay:
    rounds: list[list[Upload]]
    truth: list[set[Triple]]
    stated: list[set[Triple]]


def build_replay(facts: list[dict], rounds: list[dict], timing: str = "in_time",
                 late_agent: str = "scout", late_by: int = 2) -> Replay:
    truth = [{Triple(*t) for t in entry["truth"]} for entry in rounds]
    uploads = [Upload(item["agent"], Triple(item["subject"], item["relation"], item["object"]),
                      item["round_seen"]) for item in facts]
    delay = late_by if timing == "late" else 0
    horizon = len(truth) + delay
    delivered: list[list[Upload]] = [[] for _ in range(horizon)]
    for upload in uploads:
        shift = delay if upload.source == late_agent else 0
        at = min(upload.round_seen + shift, horizon - 1)
        delivered[at].append(upload)
    stated: list[set[Triple]] = []
    seen: set[Triple] = set()
    for round_id in range(horizon):
        seen |= {upload.fact for upload in delivered[round_id]}
        stated.append(set(seen))
    held = [truth[min(round_id, len(truth) - 1)] for round_id in range(horizon)] if truth else []
    return Replay(delivered, held, stated)


def slot_of(relations: tuple, fact: Triple) -> tuple[str, frozenset[str]] | None:
    by_name = {r.name: r for r in relations}
    relation = by_name.get(fact.predicate)
    if relation is None or not (relation.single_valued or relation.shared_slot):
        return None
    return fact.subject, frozenset(schema.conflict_group(relations, fact.predicate))


def slots(relations: tuple, facts: set[Triple]) -> dict[tuple[str, frozenset[str]], set[Triple]]:
    found: dict[tuple[str, frozenset[str]], set[Triple]] = {}
    for fact in facts:
        key = slot_of(relations, fact)
        if key is not None:
            found.setdefault(key, set()).add(fact)
    return found


def canonical(relations: tuple, facts: set[Triple]) -> set[Triple]:
    symmetric = {r.name for r in relations if r.symmetric}
    return {Triple(min(f.subject, f.object), f.predicate, max(f.subject, f.object))
            if f.predicate in symmetric else f for f in facts}


def share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def mean_defined(values: list) -> float | None:
    defined = [v for v in values if v is not None]
    return mean(defined) if defined else None


def score(store: set[Triple], truth: set[Triple], reachable: set[Triple],
          relations: tuple, disputes: set[tuple[str, str]]) -> dict:
    stored_slots = slots(relations, store)
    judged_subjects = {key[0] for key in slots(relations, reachable)}
    judged = [fact for fact in store
              if slot_of(relations, fact) is not None and fact.subject in judged_subjects]
    stale = sum(1 for fact in judged if fact not in truth)
    conflicts = [key for key, values in stored_slots.items()
                 if len(values) > 1
                 and not any((key[0], name) in disputes for name in key[1])]
    lost = reachable - store
    hit = len(store & reachable)
    precision = share(hit, len(store))
    recall = share(hit, len(reachable))
    if recall is None:
        f1 = None
    elif precision is None or precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    asked = list(slots(relations, reachable))
    answered = sum(1 for key in asked
                   if len(stored_slots.get(key, ())) == 1
                   and next(iter(stored_slots[key])) in truth)
    return {"stale": share(stale, len(judged)),
            "contradictions": share(len(conflicts), len(stored_slots)),
            "lost": share(len(lost), len(reachable)),
            "contradiction_count": len(conflicts),
            "lost_count": len(lost),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "answerability": share(answered, len(asked)),
            "stored": len(store),
            "judged": len(judged)}


def run_episode(scenario: dict, facts: list[dict], rules: tuple[str, ...], relations: tuple,
                timing: str, late_agent: str, late_by: int) -> dict[str, dict]:
    replay = build_replay(facts, scenario["rounds"], timing, late_agent, late_by)
    memories = {name: make_memory(name, relations) for name in rules}
    history: dict[str, list[dict]] = {name: [] for name in rules}
    for round_id, delivered in enumerate(replay.rounds):
        for memory in memories.values():
            memory.apply(round_id, delivered)
        truth = canonical(relations, replay.truth[round_id])
        reachable = truth & canonical(relations, replay.stated[round_id])
        for name, memory in memories.items():
            history[name].append(score(canonical(relations, memory.triples()), truth,
                                       reachable, relations, memory.disputed()))
    uploads = max(len(facts), 1)
    return {name: {"rounds": history[name],
                   "mean": {metric: mean_defined([r[metric] for r in history[name]])
                            for metric in METRICS},
                   "last": history[name][-1] if history[name] else {},
                   "calls_per_upload": memories[name].calls / uploads,
                   "tokens_per_upload": memories[name].tokens / uploads}
            for name in rules}


def bootstrap(differences: list[float], seed: int = 0) -> list[float]:
    if not differences:
        return [0.0, 0.0]
    rng = random.Random(seed)
    size = len(differences)
    means = sorted(mean(rng.choices(differences, k=size)) for _ in range(BOOTSTRAP))
    return [means[int(0.025 * BOOTSTRAP)], means[min(int(0.975 * BOOTSTRAP), BOOTSTRAP - 1)]]


def compare(per_episode: dict[str, list[dict]], reference: str) -> dict:
    if reference not in per_episode:
        return {}
    out = {}
    ours = per_episode[reference]
    for name, rows in per_episode.items():
        if name == reference or not rows:
            continue
        result = {}
        for metric in METRICS:
            pairs = [(a[metric], b[metric]) for a, b in zip(ours, rows, strict=True)
                     if a[metric] is not None and b[metric] is not None]
            differences = [a - b for a, b in pairs]
            result[metric] = {"mean": mean(differences) if differences else None,
                              "ci": bootstrap(differences), "episodes": len(differences)}
        out[f"{reference}_minus_{name}"] = result
    return out


def episode_key(path: Path) -> str:
    return path.stem


def load(dataset: str, change: str, split: str, extractor: str,
         episodes: int = 0) -> list[tuple[str, dict, list[dict], str]]:
    found = []
    for scenario_path in sorted(DATA.glob(f"*_{change}_{split}.json")):
        if not scenario_path.stem.startswith(dataset):
            continue
        facts_path = scenario_path.with_name(
            f"{scenario_path.stem}_facts_{extractor}.json")
        if not facts_path.is_file():
            continue
        found.append((episode_key(scenario_path),
                      json.loads(scenario_path.read_text()),
                      json.loads(facts_path.read_text()),
                      hashlib.sha256(scenario_path.read_bytes()
                                     + facts_path.read_bytes()).hexdigest()))
        if episodes and len(found) >= episodes:
            break
    return found


def report(dataset: str, change: str, split: str, extractor: str, timing: str,
           rules: tuple[str, ...], out: Path, episodes: int = 0, reference: str = "ours",
           late_agent: str = "scout", late_by: int = 2) -> dict:
    relations = schema.load(dataset)
    settings = load(dataset, change, split, extractor, episodes)
    per_episode: dict[str, list[dict]] = {name: [] for name in rules}
    last_round: dict[str, list[dict]] = {name: [] for name in rules}
    cost = {name: [] for name in rules}
    for _, scenario, facts, _ in settings:
        result = run_episode(scenario, facts, rules, relations, timing, late_agent, late_by)
        for name in rules:
            per_episode[name].append(result[name]["mean"])
            last_round[name].append(result[name]["last"])
            cost[name].append((result[name]["calls_per_upload"],
                               result[name]["tokens_per_upload"]))
    summary = {name: {"mean": {metric: mean_defined([row[metric] for row in rows])
                               for metric in METRICS} if rows else {},
                      "last": {metric: mean_defined([row[metric] for row in last_round[name]])
                               for metric in METRICS} if last_round[name] else {},
                      "calls_per_upload": mean([c for c, _ in cost[name]]) if cost[name] else 0.0,
                      "tokens_per_upload": mean([t for _, t in cost[name]]) if cost[name] else 0.0}
               for name, rows in per_episode.items()}
    payload = {"flags": {"dataset": dataset, "change": change, "split": split,
                         "extractor": extractor, "timing": timing, "rules": list(rules),
                         "late_agent": late_agent, "late_by": late_by,
                         "episodes": len(settings)},
               "episodes": [key for key, _, _, _ in settings],
               "data_hashes": [digest for _, _, _, digest in settings],
               "results": summary,
               "comparisons": compare(per_episode, reference)}
    out.mkdir(parents=True, exist_ok=True)
    name = f"{dataset}_{change}_{split}_{extractor}_{timing}.json"
    (out / name).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="alfworld", choices=["alfworld", "agentsnet"])
    parser.add_argument("--change", default="high", choices=["low", "high"])
    parser.add_argument("--split", default="tune", choices=["tune", "eval"])
    parser.add_argument("--timing", default="in_time", choices=["in_time", "late"])
    parser.add_argument("--late-agent", default="scout")
    parser.add_argument("--late-by", type=int, default=2)
    parser.add_argument("--extractor", default="rules", choices=["rules", "llm"])
    parser.add_argument("--rules", default=",".join(RULES))
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        demo()
        return
    rules = tuple(name for name in args.rules.split(",") if name)
    payload = report(args.dataset, args.change, args.split, args.extractor, args.timing,
                     rules, Path(args.out), args.episodes, late_agent=args.late_agent,
                     late_by=args.late_by)
    print(f"{len(payload['episodes'])} episodes")
    for name, result in payload["results"].items():
        line = "  ".join(f"{metric}=" + ("n/a" if result["mean"][metric] is None
                                          else f"{result['mean'][metric]:.3f}")
                         for metric in METRICS)
        print(f"{name:<18} {line}  calls/upload={result['calls_per_upload']:.2f}")


def demo():
    from ash.kg import Triple as T

    relations = schema.load("alfworld")
    mug_desk, mug_held, mug_fridge = (T("mug 1", "inReceptacle", "desk 1"),
                                      T("mug 1", "holds", "executor"),
                                      T("mug 1", "inReceptacle", "fridge 1"))
    scenario = {"rounds": [{"round": 0, "truth": [[mug_desk.subject, mug_desk.predicate,
                                                   mug_desk.object]]},
                           {"round": 1, "truth": [[mug_held.subject, mug_held.predicate,
                                                   mug_held.object]]},
                           {"round": 2, "truth": [[mug_fridge.subject, mug_fridge.predicate,
                                                   mug_fridge.object]]}]}
    facts = [{"agent": "scout", "round_seen": 0, "subject": mug_desk.subject,
              "relation": mug_desk.predicate, "object": mug_desk.object},
             {"agent": "executor", "round_seen": 1, "subject": mug_held.subject,
              "relation": mug_held.predicate, "object": mug_held.object},
             {"agent": "executor", "round_seen": 2, "subject": mug_fridge.subject,
              "relation": mug_fridge.predicate, "object": mug_fridge.object}]

    replay = build_replay(facts, scenario["rounds"])
    assert len(replay.rounds) == 3 and replay.stated[-1] == {mug_desk, mug_held, mug_fridge}
    assert replay.stated[0] == {mug_desk}, "only what has been delivered counts as reachable"

    late = build_replay(facts, scenario["rounds"], "late", "scout", 2)
    assert len(late.rounds) == 5, "the tail rounds still deliver the delayed facts"
    assert mug_desk not in late.stated[1], "the scout's fact has not arrived yet"
    assert mug_desk in late.stated[2], "it arrives two rounds after it was seen"
    assert late.truth[-1] == {mug_fridge}, "the tail keeps the last recorded truth"

    result = run_episode(scenario, facts, ("append_only", "untyped_overwrite", "ours"),
                         relations, "in_time", "scout", 2)
    kept = result["append_only"]["rounds"][-1]
    assert kept["lost"] == 0.0 and kept["recall"] == 1.0, kept
    assert kept["precision"] < 1.0, "it still holds two values that are no longer true"
    assert kept["judged"] == 3 and abs(kept["stale"] - 2 / 3) < 1e-9, kept
    assert kept["contradictions"] == 1.0, "two values in one slot"
    assert kept["answerability"] == 0.0, "two stored values answer nothing"

    untyped = result["untyped_overwrite"]["rounds"][-1]
    assert untyped["stale"] == 0.5, untyped
    assert untyped["contradictions"] == 1.0, "holds and inReceptacle still fight over the slot"

    mine = result["ours"]["rounds"][-1]
    assert mine["stale"] == 0.0 and mine["contradictions"] == 0.0, mine
    assert mine["f1"] == 1.0 and mine["answerability"] == 1.0, mine

    assert result["ours"]["calls_per_upload"] == 0.0, "ours never calls a model"
    for name in ("append_only", "untyped_overwrite", "ours"):
        assert set(result[name]["mean"]) == set(METRICS)

    flat = build_replay([], [], "in_time")
    assert flat.rounds == [] and flat.truth == [], "an empty episode replays to nothing"
    assert bootstrap([]) == [0.0, 0.0]
    low, high = bootstrap([0.1, 0.2, 0.3, 0.15])
    assert low <= 0.15 <= high, (low, high)
    empty = score(set(), set(), set(), relations, set())
    assert empty["stale"] is None and empty["recall"] is None and empty["f1"] is None, \
        "a round with nothing to measure is left out, not scored as zero"
    missing = score(set(), {mug_fridge}, {mug_fridge}, relations, set())
    assert missing["recall"] == 0.0 and missing["f1"] == 0.0, "an empty store that should hold a fact scores zero"
    agentsnet = schema.load("agentsnet")
    assert canonical(agentsnet, {T("b", "CONNECTED_TO", "a")}) == {T("a", "CONNECTED_TO", "b")}, \
        "a symmetric fact is compared whichever way round it was stored"
    assert canonical(agentsnet, {T("b", "HAS_STATE", "a")}) == {T("b", "HAS_STATE", "a")}
    paired = compare({"ours": [dict.fromkeys(METRICS, 1.0), dict.fromkeys(METRICS)],
                      "other": [dict.fromkeys(METRICS, 0.5), dict.fromkeys(METRICS, 0.2)]}, "ours")
    assert paired["ours_minus_other"]["f1"]["mean"] == 0.5, \
        "the comparison subtracts the other rule from ours, pairing defined episodes only"
    assert paired["ours_minus_other"]["f1"]["episodes"] == 1
    print("consistency_test demo ok: replay in time and late, the reachable truth, and every "
          "measure on the worked example")


if __name__ == "__main__":
    main()
