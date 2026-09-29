"""Synonym alignment smoke test: 4 GT concepts x 3 synonyms, K=8.

Compares shared head-init seed (same mapping function everywhere) vs
unseeded inits, unsupervised, plus a supervised sanity run.
Metrics: Hits@1, Hits@2, MRR, cross-client consistency.
(Hits@10 is vacuous at K=8.)

Run from repo root:  conda run -n qmul python experiments/syn_alignment.py
`import ash` resolves via experiments/ash -> ../ash-v2.
"""
import json
import urllib.request

import torch

from ash.global_alignment import AlignmentClient, AlignmentServer
from ash.kg import MemoryStore

VOCAB = {
    "DRONE": ["drone", "quadcopter", "uav"],
    "ROAD": ["road", "highway", "street"],
    "TARGET": ["target", "goal", "objective"],
    "BATTERY": ["battery", "power_cell", "accumulator"],
}
CLIENTS = ["A", "B", "C"]
K = 8

REL_TRIPLES = [
    ("DRONE", "REQUIRES", "BATTERY"),
    ("DRONE", "ASSOCIATED_WITH", "TARGET"),
    ("TARGET", "PART_OF", "ROAD"),
]


def nomic(names):
    out = {}
    for n in names:
        req = urllib.request.Request(
            "http://localhost:11434/api/embeddings",
            data=json.dumps({"model": "nomic-embed-text", "prompt": n}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            out[n] = torch.tensor(json.loads(r.read())["embedding"])
    return out


ENC_CACHE = {}


def encode_fn(names):
    missing = [n for n in names if n not in ENC_CACHE]
    if missing:
        ENC_CACHE.update(nomic(missing))
    return {n: ENC_CACHE[n] for n in names}


def build_clients(concept_map_fn, seed):
    clients = []
    for ci, cname in enumerate(CLIENTS):
        triples = [(VOCAB[s][ci], r, VOCAB[o][ci]) for s, r, o in REL_TRIPLES]
        clients.append(
            AlignmentClient(
                cname, MemoryStore(triples), encode_fn, K, 16,
                concept_map=concept_map_fn(ci), seed=seed,
            )
        )
    return clients


def evaluate(clients, tag):
    rows = []  # (name, concept, probs)
    for ci, c in enumerate(clients):
        for concept, names in VOCAB.items():
            rows.append((names[ci], concept, c.gen_global_map(names[ci])))
    # greedy distinct home-slot assignment from mean mass
    taken, home = set(), {}
    order = sorted(
        VOCAB,
        key=lambda c: -max(
            float(sum(r[2][k] for r in rows if r[1] == c) / 3) for k in range(K)
        ),
    )
    for concept in order:
        mean = sum((r[2] for r in rows if r[1] == concept), torch.zeros(K)) / 3
        home[concept] = max(
            (k for k in range(K) if k not in taken), key=lambda k: float(mean[k])
        )
        taken.add(home[concept])
    by_name = {e: (concept, p) for e, concept, p in rows}
    hits1 = hits2 = mrr = 0
    for e, (concept, p) in by_name.items():
        rank = 1 + int((p > p[home[concept]]).sum())
        hits1 += rank == 1
        hits2 += rank <= 2
        mrr += 1.0 / rank
    cons = cons_n = 0
    for names in VOCAB.values():
        slots = [int(by_name[n][1].argmax()) for n in names]
        for i in range(3):
            for j in range(i + 1, 3):
                cons += slots[i] == slots[j]
                cons_n += 1
    n = len(rows)
    print(
        f"[{tag}] Hits@1={hits1/n:.3f} Hits@2={hits2/n:.3f} "
        f"MRR={mrr/n:.3f} consistency={cons/cons_n:.3f}"
    )


def mine_agreement(clients):
    """Runner-side pseudo-pairs: a slot claimed by entities from >=2 clients
    is treated as one concept; all claimants are promoted (hard) in their
    owners' concept_maps. Single-client quirks never get mined."""
    by_slot = {}
    for c in clients:
        for e in c.store.entities:
            s = int(c.gen_global_map(e).argmax())
            by_slot.setdefault(s, []).append((c, e))
    n = 0
    for s, claimants in by_slot.items():
        if len({c.name for c, _ in claimants}) >= 2:
            for c, e in claimants:
                if e not in c.concept_map:
                    c.concept_map[e] = s
                    n += 1
    return n


def run_rounds(server, clients, rounds, tag, schedule=None, mine=False):
    """One federated loop. ``schedule``: per-round (lambda_sem, lambda_rel).
    ``mine``: mine cross-client agreement into concept_maps each round."""
    evaluate(clients, f"{tag} pre-round")
    for rd in range(rounds):
        lam_sem, lam_rel = schedule[rd] if schedule else (1.0, 0.0)
        frame = server.broadcast()
        for c in clients:
            c.receive(frame)
            c.fit(20)
            c.refine(lambda_sem=lam_sem, lambda_rel=lam_rel)
            if lam_rel > 0:
                c.distill(10)
        if mine:
            mine_agreement(clients)
        server.aggregate([c.send() for c in clients], server_epochs=5)
        mined = sum(len(c.concept_map) for c in clients)
        evaluate(clients, f"{tag} rd{rd} map={mined}")


def main():
    torch.manual_seed(0)
    run_rounds(
        AlignmentServer(n_concepts=K, concept_dim=16),
        build_clients(lambda ci: {}, seed=7),
        3, "shared-seed",
    )
    torch.manual_seed(0)
    run_rounds(
        AlignmentServer(n_concepts=K, concept_dim=16),
        build_clients(lambda ci: {}, seed=None),
        3, "unseeded",
    )

    IMPOSED = {"DRONE": 0, "ROAD": 1, "TARGET": 2, "BATTERY": 3}
    torch.manual_seed(0)
    run_rounds(
        AlignmentServer(n_concepts=K, concept_dim=16),
        build_clients(lambda ci: {VOCAB[c][ci]: IMPOSED[c] for c in VOCAB}, seed=7),
        1, "supervised",
    )
    torch.manual_seed(0)
    run_rounds(
        AlignmentServer(n_concepts=K, concept_dim=16),
        build_clients(lambda ci: {}, seed=7),
        4, "bootstrapped",
        schedule=[(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 2.0)],
        mine=True,
    )
    print("chance ~ Hits@1=0.125 MRR~0.34 consistency=0.125")


if __name__ == "__main__":
    main()
