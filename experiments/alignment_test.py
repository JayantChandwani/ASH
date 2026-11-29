"""Entity alignment under naming noise, on the exported facts in ``data/alignment/``.

Each episode's two agents get their own naming habits; every matcher then groups the
names they wrote into entities, and the groups are scored against the true names:

    conda run -n qmul python experiments/alignment_test.py --dataset alfworld --level N3 \\
        --model ollama/mxbai-embed-large

Two original names that differ only in formatting (`size: 39 x 49 in` and
`size: 39x49in`, written by two different WebShop pages) are one true entity.

Methods form a ladder: normaliser; fuzzy (which normalises first); embedding (which
normalises first); and ``ladder``, our global alignment: the real ``ConceptStore``,
where a name joins an entity if it is equal after cleaning, else if its spelling is
close, else if its meaning is close. The ladder keeps the cut-off tuned for fuzzy and
tunes only the embedding cut-off on top.

Levels add one kind of noise at a time: N0 none, N1 format, N2 joined or split words,
N3 paraphrases, N4 typos. ``--noise`` picks any set instead, for example
``--noise format,typo``. Instance numbers are never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import litellm
import numpy as np
import torch
from rapidfuzz.distance import JaroWinkler

from ash.global_alignment.concepts import (
    ConceptStore,
    embed_text,
    numbers_in,
    type_words,
)
from ash.global_alignment.concepts import (
    clean as normalise,
)
from ash.global_alignment.relations import load

DATA = Path(__file__).resolve().parents[1] / "data" / "alignment"
NOISE = ("format", "boundary", "paraphrase", "typo")
LEVELS = {f"N{i}": set(NOISE[:i]) for i in range(len(NOISE) + 1)}
METHODS = ("exact", "normaliser", "fuzzy", "embedding", "ladder")
COMPOUNDS = {
    "alarmclock": "alarm clock", "armchair": "arm chair", "butterknife": "butter knife",
    "cellphone": "cell phone", "coffeemachine": "coffee machine", "countertop": "counter top",
    "creditcard": "credit card", "desklamp": "desk lamp", "dishsponge": "dish sponge",
    "garbagecan": "garbage can", "glassbottle": "glass bottle", "handtowel": "hand towel",
    "handtowelholder": "hand towel holder", "houseplant": "house plant", "keychain": "key chain",
    "newspaper": "news paper", "papertowelroll": "paper towel roll",
    "peppershaker": "pepper shaker", "remotecontrol": "remote control",
    "saltshaker": "salt shaker", "sidetable": "side table", "sinkbasin": "sink basin",
    "soapbar": "soap bar", "soapbottle": "soap bottle", "spraybottle": "spray bottle",
    "stoveburner": "stove burner", "tissuebox": "tissue box", "toiletpaper": "toilet paper",
}
FORMATS: tuple[Callable[[str, str | None], str], ...] = (
    lambda kind, n: f"{kind.title()}_#{n}" if n else kind.title(),
    lambda kind, n: f"{kind.upper().replace(' ', '-')}-{int(n):02d}" if n else kind.upper(),
)
FUZZY_GRID = np.round(np.arange(0.70, 1.0001, 0.01), 2)
EMBED_GRID = np.round(np.arange(0.50, 1.0001, 0.01), 2)


def split(name: str) -> tuple[str, str | None]:
    found = re.fullmatch(r"(.*?)\s*(\d+)?", name.strip())
    return (found.group(1), found.group(2)) if found else (name, None)


def typo(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    edit = rng.choice(("drop", "swap", "replace"))
    if edit == "drop":
        return word[:i] + word[i + 1:]
    if edit == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + word[i + 1:]


@dataclass(frozen=True)
class Habit:
    agent: int
    noise: frozenset[str]
    paraphrases: dict
    typo_rate: float

    def render(self, name: str, rng: random.Random) -> str:
        kind, number = split(name)
        if self.agent == 1 and "paraphrase" in self.noise:
            kind = self.paraphrases.get(kind, kind)
        if self.agent == 1 and "boundary" in self.noise:
            kind = COMPOUNDS.get(kind, kind.replace(" ", "") if " " in kind else kind)
        if "typo" in self.noise and rng.random() < self.typo_rate:
            kind = typo(kind, rng)
        if "format" in self.noise:
            return FORMATS[self.agent](kind, number)
        return f"{kind} {number}" if number else kind


@dataclass(frozen=True)
class Item:
    agent: str
    word: str
    truth: str


def entity_names(facts: list[dict], schema: str) -> list[str]:
    structural = {r.name for r in load(schema) if r.symmetric or r.shared_slot or r.object_entity}
    names: dict[str, None] = {}
    for fact in sorted(facts, key=lambda f: f["round"]):
        names.setdefault(fact["subject"])
        if fact["relation"] in structural:
            names.setdefault(fact["object"])
    return list(names)


def noisy_items(episode: dict, schema: str, noise: frozenset[str], paraphrases: dict,
                typo_rate: float, seed: int) -> list[Item]:
    rng = random.Random(f"{seed}:{episode['id']}")
    items: dict[tuple[str, str], Item] = {}
    for index, (agent, facts) in enumerate(sorted(episode["agents"].items())):
        habit = Habit(index, noise, paraphrases, typo_rate)
        for fact in sorted(facts, key=lambda f: f["round"]):
            for name in entity_names([fact], schema):
                word = habit.render(name, rng)
                items.setdefault((agent, word), Item(agent, word, normalise(name)))
    return sorted(items.values(), key=lambda it: (it.word, it.agent))


class Embedder:

    def __init__(self, model: str):
        self.model = model
        self.cache: dict[str, np.ndarray] = {}
        self.calls = 0

    def __call__(self, texts: list[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for start in range(0, len(todo), 64):
            batch = todo[start:start + 64]
            reply = litellm.embedding(model=self.model, input=batch)
            self.calls += 1
            for text, row in zip(batch, reply.data, strict=True):
                vector = np.asarray(row["embedding"], dtype=float)
                self.cache[text] = vector / np.linalg.norm(vector)
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, 1))


def greedy(items: list[Item], similar: Callable[[str, str], float], threshold: float,
           guard: bool) -> list[int]:
    groups: list[str] = []
    labels: list[int] = []
    for item in items:
        best, best_score = None, threshold
        for g, first in enumerate(groups):
            if guard and numbers_in(first) != numbers_in(item.word):
                continue
            score = similar(first, item.word)
            if score >= best_score:
                best, best_score = g, score
        if best is None:
            groups.append(item.word)
            best = len(groups) - 1
        labels.append(best)
    return labels


def embedded(item: Item) -> str:
    return embed_text(item.word)


def concept_store(items: list[Item], embed: Embedder, threshold: float,
                  fuzzy_cut: float | None = None) -> list[int]:
    store = ConceptStore(attach_distance=1 - threshold, fuzzy_cut=fuzzy_cut)
    vectors = embed([embedded(it) for it in items])
    return [store.attach_or_mint(torch.tensor(vector, dtype=torch.float32), item.word)
            for item, vector in zip(items, vectors, strict=True)]


def cosine_groups(items: list[Item], embed: Embedder, threshold: float) -> list[int]:
    vectors = dict(zip((it.word for it in items), embed([embedded(it) for it in items]),
                       strict=True))
    return greedy(items, lambda a, b: float(vectors[a] @ vectors[b]), threshold, guard=False)


def ladder_groups(items: list[Item], embed: Embedder, fuzzy_cut: float, embed_cut: float,
                  guard: bool) -> list[int]:
    vectors = dict(zip((it.word for it in items), embed([embedded(it) for it in items]),
                       strict=True))

    def similar(a: str, b: str) -> float:
        spelled = JaroWinkler.similarity(normalise(type_words(a)), normalise(type_words(b)))
        if spelled >= fuzzy_cut:
            return 2.0 + spelled
        meant = float(vectors[a] @ vectors[b])
        return 1.0 + meant if meant >= embed_cut else 0.0

    return greedy(items, similar, 1.0 + embed_cut, guard)


def group(items: list[Item], method: str, threshold: float, guard: bool,
          embed: Embedder, fuzzy_cut: float = 1.0) -> list[int]:
    if method == "ladder":
        return (concept_store(items, embed, threshold, fuzzy_cut) if guard
                else ladder_groups(items, embed, fuzzy_cut, threshold, guard))
    if method == "exact":
        return greedy(items, lambda a, b: float(a == b), 1.0, guard)
    if method == "normaliser":
        return greedy(items, lambda a, b: float(normalise(a) == normalise(b)), 1.0, guard)
    if method == "fuzzy":
        return greedy(items, lambda a, b: JaroWinkler.similarity(
            normalise(type_words(a)), normalise(type_words(b))), threshold, guard)
    return concept_store(items, embed, threshold) if guard else cosine_groups(items, embed, threshold)


def score(items: list[Item], labels: list[int]) -> dict:
    precision, recall = [], []
    for item, label in zip(items, labels, strict=True):
        cluster = [o for o, lab in zip(items, labels, strict=True) if lab == label]
        entity = [o for o in items if o.truth == item.truth]
        right = sum(o.truth == item.truth for o in cluster)
        precision.append(right / len(cluster))
        recall.append(right / len(entity))
    wrong = sum(1 for i in range(len(items)) for j in range(i + 1, len(items))
                if labels[i] == labels[j] and items[i].truth != items[j].truth)
    across = [(i, j) for i in range(len(items)) for j in range(i + 1, len(items))
              if items[i].truth == items[j].truth and items[i].agent != items[j].agent]
    joined = sum(labels[i] == labels[j] for i, j in across)
    p, r = float(np.mean(precision)), float(np.mean(recall))
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "wrong_merges": wrong, "cross_agent_pairs": len(across),
            "cross_agent_joined": int(joined)}


def total(rows: list[dict]) -> dict:
    pairs = sum(r["cross_agent_pairs"] for r in rows)
    return {"episodes": len(rows),
            "precision": float(np.mean([r["precision"] for r in rows])),
            "recall": float(np.mean([r["recall"] for r in rows])),
            "f1": float(np.mean([r["f1"] for r in rows])),
            "wrong_merges": sum(r["wrong_merges"] for r in rows),
            "cross_agent_recall": (sum(r["cross_agent_joined"] for r in rows) / pairs
                                   if pairs else float("nan")),
            "cross_agent_pairs": pairs}


def sweep(episodes: list[list[Item]], method: str, guard: bool,
          embed: Embedder, fuzzy_cut: float = 1.0) -> list[dict]:
    grid = FUZZY_GRID if method == "fuzzy" else EMBED_GRID
    return [{"threshold": float(threshold),
             **total([score(items, group(items, method, float(threshold), guard, embed,
                                         fuzzy_cut))
                      for items in episodes])}
            for threshold in grid]


def tune(episodes: list[list[Item]], method: str, guard: bool,
         embed: Embedder, fuzzy_cut: float = 1.0) -> tuple[float, bool]:
    rows = sweep(episodes, method, guard, embed, fuzzy_cut)
    best = max(rows, key=lambda r: (-r["wrong_merges"], r["cross_agent_recall"], -r["threshold"]))
    return best["threshold"], best["wrong_merges"] == 0


def wrong_pairs(items: list[Item], labels: list[int]) -> set[tuple[str, str]]:
    clusters: dict[int, set[str]] = {}
    for item, label in zip(items, labels, strict=True):
        clusters.setdefault(label, set()).add(item.truth)
    return {(a, b) for names in clusters.values() for a in sorted(names) for b in sorted(names)
            if a < b}


def digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"cannot read {path}: {err}") from err


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--dataset", required=True,
                        choices=("alfworld", "matching", "vertex_cover", "webshop"))
    parser.add_argument("--level", default="N1", choices=sorted(LEVELS))
    parser.add_argument("--noise", default="", help=f"comma list from {NOISE}; overrides --level")
    parser.add_argument("--model", default="ollama/mxbai-embed-large")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--typo-rate", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=None,
                        help="fixed cut-off for fuzzy and embedding instead of tuning")
    parser.add_argument("--no-guard", action="store_true",
                        help="allow different numbers to merge; the server cannot turn its guard "
                             "off, so the embedding then groups by cosine to each group's first "
                             "name, like the other methods")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sweep", action="store_true",
                        help="also score fuzzy and embedding at every cut-off on the test "
                             "episodes: recall against wrong merges")
    parser.add_argument("--examples", type=int, default=10,
                        help="wrongly merged pairs to list per method")
    parser.add_argument("--out", type=Path, default=Path("outputs/alignment_test"))
    args = parser.parse_args()

    noise = frozenset(n for n in args.noise.split(",") if n) if args.noise else frozenset(LEVELS[args.level])
    unknown = noise - set(NOISE)
    if unknown:
        raise SystemExit(f"unknown noise {sorted(unknown)}; choose from {NOISE}")
    data_path = DATA / f"{args.dataset}.json"
    data = read_json(data_path)
    paraphrase_path = DATA / f"paraphrases.{args.dataset}.json"
    paraphrases = read_json(paraphrase_path)["paraphrases"] if paraphrase_path.is_file() else {}
    if "paraphrase" in noise and not paraphrases:
        print(f"note: no {paraphrase_path.name}, so paraphrase noise changes nothing here")

    episodes = [noisy_items(e, data["schema"], noise, paraphrases, args.typo_rate, args.seed)
                for e in data["episodes"]]
    if not any(len({it.agent for it in items if it.truth == name}) > 1
               for items in episodes for name in {it.truth for it in items}):
        raise SystemExit(f"{args.dataset}: no entity is named by both agents, so there is "
                         "nothing to align")
    tuning, testing = episodes[0::2], episodes[1::2]
    guard = not args.no_guard
    embed = Embedder(args.model)
    label = args.noise or args.level
    print(f"{args.dataset}, noise {label} ({', '.join(sorted(noise)) or 'none'}), "
          f"guard {'on' if guard else 'off'}, embedding {args.model}, "
          f"{len(tuning)} tuning / {len(testing)} test episodes")
    print(f"{'method':<11}{'cut-off':>8}{'P':>7}{'R':>7}{'F1':>7}{'cross-agent R':>15}"
          f"{'wrong merges':>14}")
    results = {}
    for method in args.methods.split(","):
        if method not in METHODS:
            raise SystemExit(f"unknown method {method!r}; choose from {METHODS}")
        clean = True
        fuzzy_cut = 1.0
        if method == "ladder":
            fuzzy_cut = (results["fuzzy"]["threshold"] if "fuzzy" in results
                         else tune(tuning, "fuzzy", guard, embed)[0])
        if method in ("exact", "normaliser"):
            threshold = 1.0
        elif args.threshold is not None:
            threshold = args.threshold
        else:
            threshold, clean = tune(tuning, method, guard, embed, fuzzy_cut)
        labelled = [(items, group(items, method, threshold, guard, embed, fuzzy_cut))
                    for items in testing]
        result = total([score(items, labels) for items, labels in labelled])
        wrong = sorted({pair for items, labels in labelled for pair in wrong_pairs(items, labels)})
        results[method] = {"threshold": threshold, "zero_wrong_on_tuning": clean, **result,
                           **({"fuzzy_cut": fuzzy_cut} if method == "ladder" else {}),
                           "wrong_merge_examples": [list(p) for p in wrong[:args.examples]]}
        if args.sweep and method in ("fuzzy", "embedding", "ladder"):
            results[method]["sweep"] = sweep(testing, method, guard, embed, fuzzy_cut)
        print(f"{method:<11}{threshold:>8.2f}{result['precision']:>7.2f}{result['recall']:>7.2f}"
              f"{result['f1']:>7.2f}{result['cross_agent_recall']:>15.2f}"
              f"{result['wrong_merges']:>14}" + ("" if clean else "  (no cut-off with zero "
                                                 "wrong merges on the tuning episodes)"))
        for a, b in wrong[:args.examples]:
            print(f"{'':<13}merged: {a} + {b}")

    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.dataset}_{label.replace(',', '+')}_{args.model.split('/')[-1]}" \
           f"{'_noguard' if not guard else ''}.json"
    (args.out / name).write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()}, "noise": sorted(noise),
        "data_sha256": digest(data_path), "paraphrases_sha256": digest(paraphrase_path),
        "embedding_calls": embed.calls, "results": results}, indent=2) + "\n")
    print(f"-> {args.out / name}")


if __name__ == "__main__":
    main()
