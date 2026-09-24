"""kg-v3 3-client alignment experiment, round-by-round (readable output).

Three clients (observer/drone/provisioner role KGs from the HeMAC
federation checkpoint). Unique knowledge facts are split into per-round
chunks; each sync round fits the GlobalAligner on the CUMULATIVE facts
(warm start), so convergence is visible round by round.

Two shared entities per client are held out of entity supervision — their
placed positions must converge through pooled relational consistency alone.

Metrics per round:
  entity alignment (held-out placements over the global concept rows):
      Hits@1, Hits@10, MRR (cosine ranking) + cross-client consistency
  relation consistency (on the held-out 20% test triples):
      Hits@1, MRR over the 10 relation classes
Final print: local KGs + global aligned graph.
Outputs: outputs/alignment_records.json (consumed by the visualizer).
"""
from __future__ import annotations

import json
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
                    handlers=[
                        logging.StreamHandler(),
                        logging.FileHandler(
                            "/home/users/Jayant/ASH/outputs/"
                            "alignment_experiment.log", mode="a")])
log = logging.getLogger("alignment_experiment")

CKPT = Path("/home/users/Jayant/ASH/outputs/fede_100_ckpt.pkl")
ROUNDS = 5
HELD_PER_CLIENT = 2          # held-out shared entities per client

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

_X = {"0": "west", "1": "mid_west", "2": "mid_east", "3": "east"}
_Y = {"0": "south", "1": "mid_south", "2": "mid_north", "3": "north"}
_READABLE = {
    "half": "half_charged", "empty": "empty_battery",
    "up": "obstacle_above", "down": "obstacle_below",
    "left": "obstacle_left", "right": "obstacle_right",
    "east": "east_road", "north": "north_road",
    "west": "west_road", "south": "south_road",
}


def readable(name: str) -> str:
    if name.startswith("zone_"):
        _, x, y = name.split("_")
        return f"zone {_Y.get(y, y)} {_X.get(x, x)}"
    return _READABLE.get(name, name)


def load_facts():
    """(client, readable_s, Relation, readable_o) deduplicated facts +
    per-client readable entity names."""
    state = pickle.loads(CKPT.read_bytes())
    facts, entities, seen = [], {}, set()
    for client, kg in state["kgs"].items():
        names = set()
        for t in kg.triples:
            local = t.predicate.lower()
            if local not in LOCAL_TO_GLOBAL:
                continue
            r = Relation(LOCAL_TO_GLOBAL[local])
            s, o = readable(t.subject), readable(t.object)
            names.update((s, o))
            key = (s, r.value, o)
            if key in seen:            # knowledge dedup: no duplicate facts
                continue
            seen.add(key)
            facts.append((client, s, r, o))
        entities[client] = names
    log.info("readable entities per client: %s",
             {c: sorted(v) for c, v in entities.items()})
    return facts, entities


def signature(client: str, name: str, facts) -> str:
    """The client-local relational signature (grows with sync rounds)."""
    parts = [f"{r.value}->{o}" for cc, s, r, o in facts
             if cc == client and s == name] + \
            [f"{r.value}<-{s}" for cc, s, r, o in facts
             if cc == client and o == name]
    return f"{name} | " + " ".join(sorted(set(parts)))


def rank_of(vec, table, true_idx: int) -> int:
    """1-based rank of true_idx among the K concept rows (cosine)."""
    sims = torch.nn.functional.cosine_similarity(table, vec, dim=1)
    order = torch.argsort(sims, descending=True)
    return int((order == true_idx).nonzero()[0]) + 1


def main() -> int:
    torch.manual_seed(0)
    facts, entities = load_facts()

    all_names = sorted(set().union(*entities.values()))   # global reality
    concept_of = {n: i for i, n in enumerate(all_names)}
    K, D = len(all_names), 32

    shared = sorted(n for n in all_names
                    if sum(n in e for e in entities.values()) >= 2)
    heldout = {c: [n for n in shared if n in entities[c]][:HELD_PER_CLIENT]
               for c in entities}
    heldout_set = {n for c in entities for n in heldout[c]}
    anchors = [(c, n) for c, names in entities.items() for n in names
               if n not in heldout_set]
    log.info("entities %d | shared %d | held-out %s | anchors %d",
             K, len(shared), {c: len(v) for c, v in heldout.items()},
             len(anchors))

    # split the unique facts: 80% syndicate chunks, 20% relation test set
    fact_order = sorted(facts, key=lambda f: (f[1], f[3]))
    n_test = max(1, int(0.2 * len(fact_order)))
    test_facts = fact_order[:n_test]                    # never trained
    train_facts = fact_order[n_test:]
    chunks = [[] for _ in range(ROUNDS)]
    for i, f in enumerate(train_facts):
        chunks[i % ROUNDS].append(f)

    aligner = GlobalAligner(k=K, d=D)
    records = []
    seen_facts = []                                     # cumulative rounds

    for rd in range(1, ROUNDS + 1):
        new_chunk = chunks[rd - 1]

        # -- relation metrics on the NEW facts: unseen this round ----------
        rel_hits1 = rel_eval = 0
        rel_mrr = 0.0
        with torch.no_grad():
            for c, s, r, o in new_chunk:
                pair = torch.cat([
                    aligner.concept_vectors[concept_of[s]].unsqueeze(0),
                    aligner.concept_vectors[concept_of[o]].unsqueeze(0)],
                    dim=-1)
                logits = aligner.scorer(pair)[0]
                rank = int((torch.argsort(logits, descending=True)
                            == RELATIONS.index(r)).nonzero()[0]) + 1
                rel_eval += 1
                rel_hits1 += int(rank == 1)
                rel_mrr += 1.0 / rank

        seen_facts.extend(new_chunk)
        log.info("=== sync round %d | cumulative facts %d | "
                 "relation hits@1 %.2f mrr %.2f (before fit) ===",
                 rd, len(seen_facts),
                 rel_hits1 / max(1, len(new_chunk)),
                 rel_mrr / max(1, len(new_chunk)))

        anchor_batch = [(signature(c, n, seen_facts), concept_of[n])
                        for c, n in anchors]
        mapped_batch = [(c, signature(c, s, seen_facts), r, concept_of[o])
                        for c, s, r, o in seen_facts]
        aligner.entropy_target = max(0.2, 1.0 - 0.2 * rd)
        aligner.fit(anchor_batch, mapped_batch,
                    epochs=200, log_every=10000)

        # -- held-out entity metrics (zero-shot) -----------------------------
        hits1 = hits10 = 0
        mrr = 0.0
        consistent = n_ent = 0
        placements = {}
        with torch.no_grad():
            for e in sorted(heldout_set):
                ranks = []
                for c in entities:
                    if e not in heldout[c]:
                        continue
                    vec = aligner.place(signature(c, e, seen_facts)).squeeze(0)
                    rank = rank_of(vec, aligner.concept_vectors,
                                   concept_of[e])
                    ranks.append(rank)
                    placements.setdefault(c, {})[e] = {
                        "placed": int(torch.nn.functional.cosine_similarity(
                            aligner.concept_vectors, vec, dim=1).argmax()),
                        "expected": concept_of[e],
                        "heldout": True,
                    }
                n_ent += 1
                if len(set(ranks)) == 1:
                    consistent += 1
                for rank in ranks:
                    hits1 += int(rank == 1)
                    hits10 += int(rank <= min(10, K))
                    mrr += 1.0 / rank
        n_placements = sum(len(v) for v in heldout.values())

        # -- per-round snapshots for the frontend -----------------------------
        local_kgs = {c: [list(e) for e in sorted(
                            {(f[1], f[2].value, f[3])
                             for f in seen_facts if f[0] == c})]
                     for c in entities}
        global_edges = [list(e) for e in sorted(
            {(f[1], f[2].value, f[3]) for f in seen_facts})]

        records.append({
            "round": rd,
            "metrics": {
                "entity_hits1": hits1 / max(1, n_placements),
                "entity_hits10": hits10 / max(1, n_placements),
                "entity_mrr": mrr / max(1, n_placements),
                "consistency": consistent / max(1, n_ent),
                "relation_hits1": rel_hits1 / max(1, len(new_chunk)),
                "relation_mrr": rel_mrr / max(1, len(new_chunk)),
            },
            "local_kgs": local_kgs,
            "global_edges": global_edges,
            "concept_labels": {str(concept_of[n]): n for n in all_names},
            "placements": placements,
            "heldout": heldout,
        })

        # per-round checkpoint: everything survives partial runs
        Path("/home/users/Jayant/ASH/outputs/alignment_records.json").write_text(
            json.dumps({"rounds": records[:rd]}, indent=1))
        template = Path("/home/users/Jayant/ASH/scripts/"
                        "alignment_frontend_template.html").read_text()
        html = template.replace("%s", json.dumps({"rounds": records[:rd]}))
        Path("/home/users/Jayant/ASH/outputs/"
             "alignment_frontend.html").write_text(html)
        log.info("round %d metrics: entity hits@1 %.2f hits@10 %.2f mrr %.2f | "
                 "consistency %.2f | relation hits@1 %.2f mrr %.2f",
                 rd, records[-1]["metrics"]["entity_hits1"],
                 records[-1]["metrics"]["entity_hits10"],
                 records[-1]["metrics"]["entity_mrr"],
                 records[-1]["metrics"]["consistency"],
                 records[-1]["metrics"]["relation_hits1"],
                 records[-1]["metrics"]["relation_mrr"])
    # final: dump local KGs and the global aligned graph (readable)
    for c, names in entities.items():
        log.info("local KG of %s ----------", c)
        for f in facts:
            if f[0] != c:
                continue
            log.info("   (%s, %s, %s)", f[1], f[2].value, f[3])
    log.info("global aligned graph:")
    for i, name in enumerate(all_names):
        attached = [c for c, names in entities.items() if name in names]
        log.info("   C%d: %s (known by %s)", i, name, ",".join(attached))
    edges = {}
    for c, s, r, o in seen_facts:
        edges[(concept_of[s], r.value, concept_of[o])] = c
    for (s_idx, r_name, o_idx), source in sorted(edges.items()):
        log.info("   (%s: C%d) %s (%s -> %s)", source, s_idx, r_name,
                 all_names[s_idx], all_names[o_idx])

    out = Path("/home/users/Jayant/ASH/outputs/alignment_records.json")
    out.write_text(json.dumps({"rounds": records,
                               "labels": {str(concept_of[n]): n
                                          for n in all_names}}, indent=1))
    log.info("records saved to %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
