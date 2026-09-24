"""Tier-1 gate: does FedE aggregation beat isolation on link prediction?

FEDE_PLAN.md Step 3 acceptance: two synthetic clients with overlapping
vocabularies train on their own triples only. Arms:

  isolation -- one pull of a random global table, then train alone (no sharing)
  FedE      -- real server rounds (register -> broadcast -> train -> aggregate)

Metric: filtered tail-ranking MRR on held-out facts, split by provenance:

  own    -- A's held-out facts (A trained on both endpoints)
  cross  -- B's held-out facts (A never trained those entities; only transfer)
  unseen -- facts over entities no client trained on (sanity: ~random)

Decision (plan): FedE > isolation on cross -> latent transfer works.
Run:  python scripts/test_fede_gate.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from ash.fede.client import FedClient
from ash.fede.server import FedServer
from ash.fede.simulation import run_round
from ash.knowledge import KnowledgeGraph, TransE

SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 5          # local epochs per round (isolation gets ROUNDS * EPOCHS)
ROUNDS = 3
RELATIONS = ["r1", "r2"]
N_TRAIN = 40        # facts per client
N_PROBE = 20        # held-out probes per category
N_HIDDEN = 4        # entities neither client ever trains on
CONFIGS = [         # (name, n_entities, shared fraction)
    ("none", 24, 0.00),
    ("low", 16, 0.125),
    ("mid", 28, 0.40),
    ("high", 28, 0.68),
]


def make_world(n_ent, overlap, rng):
    """Split the entity pool; sample train facts and held-out probes."""
    n_shared = round(n_ent * overlap)
    rest = n_ent - n_shared
    shared = [f"e{i}" for i in range(n_shared)]
    a_ents = shared + [f"a{i}" for i in range(rest // 2)]
    b_ents = shared + [f"b{i}" for i in range(rest - rest // 2)]
    hidden = [f"h{i}" for i in range(N_HIDDEN)]

    def facts(ents, k):
        out = set()
        while len(out) < k:
            s, o = rng.choice(ents), rng.choice(ents)
            if s != o:
                out.add((s, rng.choice(RELATIONS), o))
        return sorted(out)

    train_a, train_b = facts(a_ents, N_TRAIN), facts(b_ents, N_TRAIN)
    probes = {"own": facts(a_ents, N_PROBE),
              "cross": facts(b_ents, N_PROBE),
              "unseen": facts(hidden, N_PROBE)}
    names = sorted({e for t in train_a + train_b + sum(probes.values(), [])
                    for e in (t[0], t[2])})
    return train_a, train_b, probes, names


def train_arm(train_a, train_b, names, seed, fede):
    """Train client A (plus B for FedE) and return A's KG over the union table."""
    torch.manual_seed(seed)
    kg_a, kg_b = KnowledgeGraph(train_a), KnowledgeGraph(train_b)
    reg = {n: i for i, n in enumerate(names)}
    if not fede:
        r = TransE(1, 1).embedding_range
        E = torch.empty(len(names), 32).uniform_(-r, r)
        kg_a.pull(E, reg)
        kg_a.train(epochs=EPOCHS * ROUNDS)
        return kg_a, reg
    server = FedServer()
    server.register(names)                # same union vocabulary for fairness
    clients = [FedClient("A", kg_a), FedClient("B", kg_b)]
    for _ in range(ROUNDS):
        run_round(server, clients, local_epochs=EPOCHS)
    E, reg = server.broadcast()
    kg_a.pull(E, reg)                     # act-time uses the consensus geometry
    return kg_a, reg


def mrr(kg, probes, known, reg):
    """Filtered tail-ranking MRR: rank each true tail among registry rows."""
    rel_ids = kg._rel_ids()
    inv = {i: n for n, i in reg.items()}
    total, n = 0.0, 0
    for h, r, t in probes:
        if h not in reg or t not in reg or r not in rel_ids or r not in kg._trained_rels:
            continue
        sc = kg.model.tail_scores(torch.tensor([reg[h]]), torch.tensor([rel_ids[r]]),
                                  torch.arange(kg.model.ent.size(0)))[0].detach()
        for other in known.get((h, r), ()):          # filtered setting
            if other != t and other in reg:
                sc[reg[other]] = float("-inf")
        total += 1.0 / (int((sc > sc[reg[t]]).sum()) + 1)
        n += 1
    return total / n if n else float("nan")


def fmt(x):
    return f"{x:.3f}"


def main():
    pooled = {"isolation": [], "FedE": []}
    for ci, (name, n_ent, overlap) in enumerate(CONFIGS):
        acc = {cat: {"isolation": [], "FedE": []} for cat in ("own", "cross", "unseen")}
        names: list[str] = []
        for seed in SEEDS:
            rng = random.Random(seed * 1000 + ci)
            train_a, train_b, probes, names = make_world(n_ent, overlap, rng) 
            known = {}
            for h, r, t in train_a + train_b + sum(probes.values(), []):
                known.setdefault((h, r), set()).add(t)
            for arm, fede in (("isolation", False), ("FedE", True)):
                kg, reg = train_arm(train_a, train_b, names, seed, fede)
                for cat, ps in probes.items():
                    acc[cat][arm].append(mrr(kg, ps, known, reg))
        print(f"config={name} entities={len(names) - N_HIDDEN}  overlap={overlap:.2f}")
        for cat in ("own", "cross", "unseen"):
            iso = sum(acc[cat]["isolation"]) / len(SEEDS)
            fed = sum(acc[cat]["FedE"]) / len(SEEDS)
            print(f"  {cat:<6} isolation={fmt(iso)}  FedE={fmt(fed)}")
            if cat == "cross":
                pooled["isolation"] += acc[cat]["isolation"]
                pooled["FedE"] += acc[cat]["FedE"]
    di = sum(pooled["isolation"]) / len(pooled["isolation"])
    df = sum(pooled["FedE"]) / len(pooled["FedE"])
    verdict = "PASS: latent transfer works" if df > di else "FAIL: no transfer, stop"
    print(f"\nFedE - isolation on cross (pooled): {df - di:+.3f} -> {verdict}")


if __name__ == "__main__":
    main()
