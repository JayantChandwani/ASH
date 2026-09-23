"""V1 gate: does kg-v3 alignment converge on real federation data?

Uses the saved HeMAC federation checkpoint (3 role KGs, 100 episodes of
triples). Global reality = one concept row per distinct entity NAME (the
string-identity ground truth we hold the mechanism against). Per-client
encoders see (name + local relational context) descriptions; only the
ANCHOR subset is supervised via L_entity; everything else must align
through pooled L_relation.

Gate (design doc §7): held-out placement consistency >= 80%.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from global_alignment.relations import relation_from_local
from global_alignment.sync import GlobalFrame, LocalMapper

CKPT = Path(__file__).parent.parent / "outputs" / "fede_100_ckpt.pkl"
HOLDOUT_FRACTION = 0.4          # of shared-name entities held out as test


def load_facts():
    state = pickle.loads(CKPT.read_bytes())
    facts = []                                    # (client, s, r_cls, o)
    entities: dict[str, set] = {}                 # client -> names
    for client, kg in state["kgs"].items():
        names = set()
        for t in kg.triples:
            try:
                r = relation_from_local(t.predicate)
            except KeyError:
                continue
            names.add(t.subject)
            names.add(t.object)
            facts.append((client, t.subject, r, t.object))
        entities[client] = names
    return facts, entities


def build_inputs(facts, entities):
    """Per (client, entity): name + local relational signature as text."""
    sig: dict[tuple[str, str], list[str]] = {}
    for client, s, r, o in facts:
        sig.setdefault((client, s), []).append(f"{r.value}->{o}")
        sig.setdefault((client, o), []).append(f"{r.value}<-{s}")
    desc = {(client, name): f"{name} | " + " ".join(sorted(set(v)))
            for (client, name), v in sig.items()}
    return desc


def main():
    torch.manual_seed(0)
    facts, entities = load_facts()
    desc = build_inputs(facts, entities)

    # global reality: one concept row per distinct entity name
    all_names = sorted(set().union(*entities.values()))
    concept_of = {name: i for i, name in enumerate(all_names)}
    K, D = len(all_names), 32

    shared = [n for n in all_names
              if sum(n in ents for ents in entities.values()) >= 2]
    perm = torch.randperm(len(shared),
                          generator=torch.Generator().manual_seed(7)).tolist()
    n_test = max(1, int(HOLDOUT_FRACTION * len(shared)))
    test_names = [shared[i] for i in perm[:n_test]]
    anchor_names = [shared[i] for i in perm[n_test:]]
    print(f"entities: {len(all_names)} | shared names: {len(shared)} "
          f"(anchors: {len(anchor_names)}, held-out test: {len(test_names)})")

    from global_alignment.relations import RELATIONS
    rel_index = {r.value: i for i, r in enumerate(RELATIONS)}
    mapped = [(concept_of[s], rel_index[r.value], concept_of[o])
              for client, s, r, o in facts]

    frame = GlobalFrame(k=K, d=D)
    mappers = {c: LocalMapper(c, k=K, d=D) for c in entities}
    placements = {c: [(desc[(c, n)], concept_of[n]) for n in anchor_names
                      if (c, n) in desc] for c in entities}

    f_first, f_last = frame.fit(mapped, epochs=300)
    print(f"  frame: pooled relation loss {f_first:.3f} -> {f_last:.3f}")
    for c, m in mappers.items():
        a_first, a_last = m.fit(placements[c], epochs=300)
        print(f"  mapper[{c}]: anchor loss {a_first:.3f} -> {a_last:.3f}")

    # test: held-out entities placed consistently by INDEPENDENT encoders
    total = consistent = cross_agree = 0
    with torch.no_grad():
        for name in test_names:
            nearest_by_client = []
            for c in entities:
                if (c, name) not in desc:
                    continue
                v = mappers[c].place(desc[(c, name)], frame.G)
                nearest = int(torch.nn.functional.cosine_similarity(
                    frame.G, v.unsqueeze(0), dim=1).argmax())
                nearest_by_client.append(nearest)
                total += 1
            agree = len(set(nearest_by_client)) == 1
            correct = agree and nearest_by_client[0] == concept_of[name]
            cross_agree += agree
            consistent += correct
            print(f"  test {name!r}: placements={nearest_by_client} "
                  f"expected={concept_of[name]} "
                  f"{'OK' if correct else ('AGREE-ONLY' if agree else 'DISAGREE')}")
    acc = consistent / max(total, 1)
    verdict = "PASS" if acc >= 0.8 else "FAIL"
    print(f"\nheld-out placement: {consistent}/{total} consistent AND correct "
          f"({acc:.0%}); cross-client agreement (any row): {cross_agree}/{total}")
    print(f"V1 gate (>= 0.80): {verdict}")


if __name__ == "__main__":
    main()
