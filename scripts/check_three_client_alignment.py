"""Proper 3-client alignment experiment for ash.global_alignment.

Ground truth: the HeMAC federation checkpoint (3 role clients, 100
episodes). The global concept space = one row per distinct entity NAME
(string identity defines co-reference). A held-out subset of shared-name
entities gets NO entity-alignment supervision, so their placement must
come from pooled relational consistency + the frozen encoder's
generalization.

Metrics:
  M1 held-out placement accuracy + cross-client consistency (gate >= 0.8)
  M2 relation-prediction accuracy on held-out deduplicated triples
     (+ majority-class baseline)
  telemetry: diversity (max |cos| of concept rows), assignment mass
"""
from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

sys.path.insert(0, "/home/users/Jayant/ASH")

import torch
from ash.global_alignment.model import GlobalAligner
from ash.global_alignment.relations import RELATIONS, Relation

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(
                                  Path("/home/users/Jayant/ASH/outputs/"
                                       "three_client_alignment.log"),
                                  mode="a")])
log = logging.getLogger("three_client")

CKPT = Path("/home/users/Jayant/ASH/outputs/fede_100_ckpt.pkl")
LOCAL_TO_GLOBAL = {
    "recommends": "RECOMMENDS", "avoids": "AVOIDS",
    "requires_first": "REQUIRES", "requires": "REQUIRES",
    "depends_on": "DEPENDS_ON", "enables": "ENABLES",
    "can_go": "ENABLES", "located_in": "PART_OF",
    "part_of": "PART_OF", "causes": "CAUSES", "prevents": "PREVENTS",
    "detects": "ASSOCIATED_WITH", "charge": "ASSOCIATED_WITH",
    "near": "ASSOCIATED_WITH", "at": "ASSOCIATED_WITH",
    "far": "ASSOCIATED_WITH", "sees_obstacle": "ASSOCIATED_WITH",
    "carries": "ASSOCIATED_WITH", "heading": "ASSOCIATED_WITH",
    "conflicts_with": "CONFLICTS_WITH", "associated_with": "ASSOCIATED_WITH",
}


def load_facts():
    state = pickle.loads(CKPT.read_bytes())
    facts = []                    # (client, s_name, r_class, o_name)
    entities: dict[str, set] = {}
    for client, kg in state["kgs"].items():
        names = set()
        for t in kg.triples:
            local = t.predicate.lower()
            if local not in LOCAL_TO_GLOBAL:
                continue
            r_name = LOCAL_TO_GLOBAL[local]
            names.update((t.subject, t.object))
            facts.append((client, t.subject, Relation(r_name), t.object))
        entities[client] = names
    dedup = {}
    for f in facts:
        dedup[(f[1], f[2], f[3])] = f[0]     # key: (s, r, o) -> first client
    unique = [(s, r, o, c) for (s, r, o), c in dedup.items()]
    log.info("raw client triples: %d -> unique (s,r,o): %d", len(facts), len(unique))
    log.info("entities per client: %s", {c: len(v) for c, v in entities.items()})
    return unique, entities


def signature(client: str, name: str, facts) -> str:
    parts = [f"{r.value}->{o}" for cc, s, r, o in facts
             if cc == client and s == name] + \
            [f"{r.value}<-{s}" for cc, s, r, o in facts
             if cc == client and o == name]
    return f"{name} | " + " ".join(sorted(set(parts)))


def main() -> int:
    torch.manual_seed(0)
    facts, entities = load_facts()

    all_names = sorted(set().union(*entities.values()))
    concept_of = {n: i for i, n in enumerate(all_names)}
    K, D = len(all_names), 32

    shared = [n for n in all_names
              if sum(n in e for e in entities.values()) >= 2]
    perm = torch.randperm(len(shared),
                          generator=torch.Generator().manual_seed(7)).tolist()
    n_test = max(1, int(0.4 * len(shared)))
    test_names = [shared[i] for i in perm[:n_test]]      # no entity supervision
    anchor_names = [shared[i] for i in perm[n_test:]]
    log.info("entities %d | shared %d (anchors %d, held-out %d)",
             len(all_names), len(shared), len(anchor_names), len(test_names))

    # description per (client, entity): name + local relational signature
    desc = {(c, n): signature(c, n, facts)
            for c in entities for n in entities[c]}

    # triple split (unique): 80% train / 20% held-out for M2
    rperm = torch.randperm(len(facts),
                           generator=torch.Generator().manual_seed(11)).tolist()
    n_rel_test = max(1, int(0.2 * len(facts)))
    rel_test = [facts[i] for i in rperm[:n_rel_test]]
    rel_train = [facts[i] for i in rperm[n_rel_test:]]

    anchors = [(signature(c, n, facts), concept_of[n])
               for c in entities for n in entities[c]
               if n in anchor_names
               or sum(n in e for e in entities.values()) == 1]
    log.info("anchor assignments: %d (held-out entities get no entity "
             "supervision)", len(anchors))

    mapped_train = [(c, signature(c, s, facts), r, concept_of[o])
                    for s, r, o, c in rel_train]

    aligner = GlobalAligner(k=K, d=D)
    aligner.fit(anchors, mapped_train, epochs=400, log_every=100)

    ok = True
    with torch.no_grad():
        # M1: held-out entity placement (no entity supervision)
        consistent = correct = total = 0
        for name in test_names:
            rows = []
            for c in entities:
                if (c, name) in desc:
                    placed = aligner.logits(desc[(c, name)]).softmax(-1) \
                        @ aligner.concept_vectors
                    nearest = int(torch.nn.functional.cosine_similarity(
                        aligner.concept_vectors, placed, dim=1).argmax())
                    rows.append(nearest)
                    total += 1
            agree = len(set(rows)) == 1
            correct_pair = agree and rows[0] == concept_of[name]
            consistent += int(agree)
            correct += int(correct_pair)
            log.info("M1 held-out %-10s -> %s (true %d) %s",
                     name, rows, concept_of[name],
                     "OK" if correct_pair else
                     ("CONSISTENT-ONLY" if agree else "DISAGREE"))
        m1 = correct / max(total, 1)
        log.info("M1 held-out placement: consistent %d/%d, correct %d/%d "
                 "(gate >= 0.80)", consistent, total, correct, total)
        ok = ok and m1 >= 0.8

        # M2: relation accuracy on held-out unique triples
        hits = []
        for s, r, o, c in rel_test:
            pred = aligner.predict_relation(concept_of[s], concept_of[o])
            hits.append(pred is r)
        acc = sum(hits) / max(len(hits), 1)
        baseline = max(sum(1 for s, r, o, c in rel_test if r is rel)
                       for rel in set(r for _, r, _, _ in rel_test)) \
            / max(len(rel_test), 1)
        log.info("M2 relation accuracy: %d/%d (%.0f%%); "
                 "majority baseline %.0f%%",
                 sum(hits), len(hits), 100 * acc,
                 100 * baseline)
        ok = ok and acc > baseline

        # telemetry
        normed = torch.nn.functional.normalize(aligner.concept_vectors, dim=1)
        sim = normed @ normed.T
        max_cos = float(sim[~torch.eye(sim.size(0),
                                       dtype=torch.bool)].abs().max())
        log.info("diversity: max |cos| of concept rows %.3f "
                 "(collapse guard < 0.9)", max_cos)
        ok = ok and max_cos < 0.9

    log.info("RESULT: %s", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
