"""Tier-1.5 gate: do shared strategic verb rows transfer strategy cross-client?

Entity-only FedE (Tier-1) transfers geometry but not verbs. This gate uses two
clients whose ONLY shared vocabulary is the strategic lexicon:

  A trains (a*, recommends|avoids, a*)          -- "drone-side" strategy facts
  B trains (b*, recommends|requires_first, b*)  -- "provisioner-side" facts

Arms:
  isolation     -- random global table, train alone (no sharing)
  FedE          -- entity rows shared, relation rows private
  FedE+lexicon  -- entity rows + lexicon relation rows shared (mean over owners)

Metric: filtered tail-ranking MRR on held-out probes, split by verb ownership:

  own           -- A's held-out facts (A trained those verbs on its entities)
  cross_shared  -- B facts with "recommends"  (verb name known to A, row private)
  cross_private -- B facts with "requires_first" (A never had the verb at all)

Decision: FedE+lexicon > FedE on cross, esp. cross_private which is exactly 0
without the lexicon (A cannot even address the predicate). That is the claim
"sharing the fixed verb list transfers strategy across disjoint vocabularies".

Run:  python scripts/test_lexicon_gate.py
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
EPOCHS = 5
ROUNDS = 4
N_TRAIN = 40
N_PROBE = 20
N_ENT = 28
N_SHARED = 8
A_RELS = ["recommends", "avoids"]
B_RELS = ["recommends", "requires_first"]
ARMS = ("isolation", "FedE", "FedE+lexicon")


def make_world(rng):
    """Shared entity core + private per-client entities; disjoint verb sets."""
    shared = [f"s{i}" for i in range(N_SHARED)]
    rest = [f"p{i}" for i in range(N_ENT - N_SHARED)]
    a_ents = shared + rest[:len(rest) // 2]
    b_ents = shared + rest[len(rest) // 2:]

    def facts(ents, rels, k):
        out = set()
        while len(out) < k:
            s, o = rng.choice(ents), rng.choice(ents)
            if s != o:
                out.add((s, rng.choice(rels), o))
        return sorted(out)

    train_a = facts(a_ents, A_RELS, N_TRAIN)
    train_b = facts(b_ents, B_RELS, N_TRAIN)
    probes = {
        "own": facts(a_ents, A_RELS, N_PROBE),
        "cross_shared": facts(b_ents, ["recommends"], N_PROBE),
        "cross_private": facts(b_ents, ["requires_first"], N_PROBE),
    }
    names = sorted({e for t in train_a + train_b + sum(probes.values(), [])
                    for e in (t[0], t[2])})
    return train_a, train_b, probes, names


def train_arm(train_a, train_b, names, seed, arm):
    """Train client A (plus B when sharing) and return A's KG over the union."""
    torch.manual_seed(seed)
    kg_a, kg_b = KnowledgeGraph(train_a), KnowledgeGraph(train_b)
    reg = {n: i for i, n in enumerate(names)}
    if arm == "isolation":
        r = TransE(1, 1).embedding_range
        E = torch.empty(len(names), 32).uniform_(-r, r)
        kg_a.pull(E, reg)
        kg_a.train(epochs=EPOCHS * ROUNDS)
        return kg_a, reg
    server = FedServer()
    server.register(names)
    clients = [FedClient("A", kg_a), FedClient("B", kg_b)]
    lex = arm == "FedE+lexicon"
    for _ in range(ROUNDS):
        run_round(server, clients, local_epochs=EPOCHS, share_lexicon=lex)
    E, reg = server.broadcast()
    kg_a.pull(E, reg, server.broadcast_lexicon() if lex else {})
    return kg_a, reg


def mrr(kg, probes, known, reg):
    """Filtered tail-ranking MRR; unanswerable probes count 0 (the wall)."""
    rel_ids = kg._rel_ids()
    total, n = 0.0, 0
    for h, r, t in probes:
        if h not in reg or t not in reg or r not in rel_ids or r not in kg._trained_rels:
            continue
        sc = kg.model.tail_scores(torch.tensor([reg[h]]), torch.tensor([rel_ids[r]]),
                                  torch.arange(kg.model.ent.size(0)))[0].detach()
        for other in known.get((h, r), ()):
            if other != t and other in reg:
                sc[reg[other]] = float("-inf")
        total += 1.0 / (int((sc > sc[reg[t]]).sum()) + 1)
        n += 1
    return total / n if n else 0.0


def main():
    acc = {cat: {arm: [] for arm in ARMS}
           for cat in ("own", "cross_shared", "cross_private")}
    for seed in SEEDS:
        rng = random.Random(seed)
        train_a, train_b, probes, names = make_world(rng)
        known = {}
        for h, r, t in train_a + train_b + sum(probes.values(), []):
            known.setdefault((h, r), set()).add(t)
        for arm in ARMS:
            kg, reg = train_arm(train_a, train_b, names, seed, arm)
            for cat, ps in probes.items():
                acc[cat][arm].append(mrr(kg, ps, known, reg))
    print(f"clients: {N_SHARED} shared + private entities, disjoint verb sets")
    print(f"{'':14}" + "".join(f"{a:>14}" for a in ARMS))
    means = {}
    for cat in ("own", "cross_shared", "cross_private"):
        row = [sum(acc[cat][a]) / len(SEEDS) for a in ARMS]
        means[cat] = dict(zip(ARMS, row))
        print(f"{cat:<14}" + "".join(f"{v:>14.3f}" for v in row))
    fed, lex = means["cross_private"]["FedE"], means["cross_private"]["FedE+lexicon"]
    fed_cs = means["cross_shared"]["FedE"]
    lex_cs = means["cross_shared"]["FedE+lexicon"]
    ok = lex > fed + 0.02 and lex_cs > fed_cs - 0.005
    verdict = ("PASS: shared verb rows transfer strategy"
               if ok else "FAIL: lexicon does not recover cross transfer")
    print(f"\ncross_private FedE={fed:.3f} -> lexicon={lex:.3f}; "
          f"cross_shared {fed_cs:.3f} -> {lex_cs:.3f}\n{verdict}")


if __name__ == "__main__":
    main()
