"""Prototype-grounded alignment test: 4 concepts x 3 synonyms.

Loop: clients send words+embeddings+triples -> server grounds to slots ->
broadcast -> clients render -> measure. Plus a tau sweep (split/merge
behavior) and a retrieval check over labeled triples.

Run from repo root:  conda run -n qmul python experiments/syn_alignment.py
"""
import json
import urllib.request

import torch

from ash.global_alignment import AlignmentClient, AlignmentConfig, AlignmentServer
from ash.global_alignment.ppr import PPRRetriever
from ash.kg import KGStore

VOCAB = {
    "DRONE": ["drone", "quadcopter", "uav"],
    "ROAD": ["road", "highway", "street"],
    "TARGET": ["target", "goal", "objective"],
    "BATTERY": ["battery", "power_cell", "cell"],
}
CLIENTS = ["A", "B", "C"]

REL_TRIPLES = [
    ("DRONE", "CONNECTED_TO", "BATTERY"),
    ("DRONE", "CONNECTED_TO", "TARGET"),
    ("TARGET", "CONNECTED_TO", "ROAD"),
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


def build_clients():
    clients = []
    for ci, cname in enumerate(CLIENTS):
        triples = [(VOCAB[s][ci], r, VOCAB[o][ci]) for s, r, o in REL_TRIPLES]
        clients.append(AlignmentClient(cname, KGStore(triples), encode_fn))
    return clients


def evaluate(server, tag):
    cs = server.concepts
    n = len(cs.slots)
    slot_of = {}
    for concept, names in VOCAB.items():
        for w in names:
            s, _ = cs.nearest(ENC_CACHE[w])
            slot_of[w] = s
    # home slot per concept: most alias mass (collisions allowed; merges
    # then show up in slot count + purity, not as a crash)
    home = {}
    for concept in VOCAB:
        home[concept] = max(
            range(n),
            key=lambda k: sum(cs.slots[k].aliases.get(w, 0) for w in VOCAB[concept]),
        )
    # rank home slot by prototype distance per word
    hits1 = mrr = cons = cons_n = 0
    for concept, names in VOCAB.items():
        for w in names:
            ds = sorted(range(n), key=lambda k: cs.distance(ENC_CACHE[w],
                                                             cs.slots[k].prototype))
            rank = ds.index(home[concept]) + 1
            hits1 += rank == 1
            mrr += 1.0 / rank
    for names in VOCAB.values():
        slots = [slot_of[w] for w in names]
        for i in range(3):
            for j in range(i + 1, 3):
                cons += slots[i] == slots[j]
                cons_n += 1
    # alias purity: share of alias mass on the majority concept per slot
    pur = sum(
        max(sum(s.aliases.get(w, 0) for w in names) for names in VOCAB.values())
        / max(sum(s.aliases.values()), 1)
        for s in cs.slots
    ) / max(n, 1)
    print(f"[tau={tag}] slots={n} Hits@1={hits1/12:.3f} MRR={mrr/12:.3f} "
          f"consistency={cons/cons_n:.3f} purity={pur:.3f}")
    return n


def retrieval_check(server):
    store = KGStore(server.labeled_triples())
    hits = PPRRetriever(store).retrieve(["drone"], k=8)
    keys = [h.key() for h in hits]
    assert set(keys[:2]) == {("drone", "CONNECTED_TO", "battery"),
                             ("drone", "CONNECTED_TO", "target")}, keys
    assert ("target", "CONNECTED_TO", "road") in keys, keys  # no query tokens
    print("retrieval ok:", [(k[0], k[1], k[2]) for k in keys])


def main():
    for tau in (0.3, 0.4, 0.55):
        torch.manual_seed(0)
        server = AlignmentServer(AlignmentConfig(attach_distance=tau))
        clients = build_clients()
        for rd in range(2):  # rd1 re-sends: idempotent, nothing new
            server.aggregate([c.send() for c in clients])
            frame = server.broadcast()
            for c in clients:
                c.receive(frame)
        n = evaluate(server, tau)
        if tau == 0.4:
            assert n == 4, [server.concepts.render(i) for i in range(n)]
            for i in range(n):
                print("  " + server.concepts.render(i))
            # client-side rendering: B's words for each slot
            b = clients[1]
            print("  B renders:", [b.render(i) for i in range(n)])
            retrieval_check(server)

    # phased join: A+B establish the ontology; a newcomer speaking a rare
    # synonym (accumulator: semantically orphaned) joins later. Pure distance
    # would mint it solo; the relational veto should attach it to battery.
    torch.manual_seed(0)
    server = AlignmentServer(AlignmentConfig(attach_distance=0.4))
    server.aggregate([c.send() for c in build_clients()[:2]])  # A+B
    joiner_words = {"DRONE": "uav", "ROAD": "street", "TARGET": "objective",
                    "BATTERY": "accumulator"}
    triples = [(joiner_words[s], r, joiner_words[o]) for s, r, o in REL_TRIPLES]
    joiner = AlignmentClient("J", KGStore(triples), encode_fn)
    server.aggregate([joiner.send()])
    n = len(server.concepts.slots)
    bat = next(i for i, s in enumerate(server.concepts.slots)
               if s.label == "battery")
    assert n == 4, [server.concepts.render(i) for i in range(n)]
    assert "accumulator" in server.concepts.slots[bat].aliases, \
        server.concepts.render(bat)
    print(f"[join] slots={n}, accumulator -> '{server.concepts.slots[bat].label}':",
          server.concepts.render(bat))


if __name__ == "__main__":
    main()
