"""Multi-round stability + mid-run dynamics for prototype-grounded alignment.

Why this exists: ``docs/PROTOTYPE_ALIGNMENT.md`` reports **2 rounds only**,
and lists "no mid-run dynamics tested — mint-under-drift, relabel
triggers, extractor-driven novelty" as an open limit (§7.2). This runs the
same vocabulary and the same grounded triples for N rounds, checks the
state is a fixed point, then injects late arrivals and checks each attaches
or mints correctly.

Uses the same RELATIONS, vocabulary, grounded triples and encoder as
``experiments/syn_alignment.py`` (imported, not re-declared) so its numbers
are directly comparable to the 2-round results in the doc.

Run from repo root:
    conda run -n qmul python experiments/multi_round_alignment.py
"""
import torch

from ash.global_alignment import AlignmentClient, AlignmentServer
from ash.kg import KGStore
from syn_alignment import (
    CLIENTS, ENC_CACHE, REL_TRIPLES, VOCAB, encode_fn)

LATE_SYNONYM = "rotorcraft"     # synonym of DRONE -> must attach, not mint
# Verified against nomic-embed-text after the phase-2 drift: trombone sits
# 0.497 from the nearest prototype, clear of tau=0.4. Do NOT use an
# adjacent word here: 'turbine' measures 0.456 before the drift and 0.381
# after it, so phase 2's prototype move flips it from mint to attach.
LATE_NOVEL = "trombone"
N_STATIC_ROUNDS = 6


def client_for(source, words):
    """One client whose vocabulary is {concept: word}."""
    triples = [(words[s], r, words[o]) for s, r, o in REL_TRIPLES]
    return AlignmentClient(source, KGStore(triples), encode_fn)


def base_clients():
    return [client_for(c, {k: v[i] for k, v in VOCAB.items()})
            for i, c in enumerate(CLIENTS)]


def snapshot(server):
    """Everything that should be a fixed point once the vocabulary is in."""
    cs = server.concepts
    return {"n": len(cs.slots),
            "aliases": [sorted(s.aliases) for s in cs.slots],
            "mass": [round(s.mass, 4) for s in cs.slots],
            "labels": [s.label for s in cs.slots],
            "evidence": len(server.evidence),
            "counts": dict(server.relation_counts)}


def quality(server):
    """Recompute alignment independently of the server's cached mapping:
    does each word still sit nearest the slot its own concept occupies, and
    is every slot dominated by one ground-truth concept? Purity ignores
    words outside VOCAB (late arrivals are unlabelled by construction)."""
    cs = server.concepts
    owner = {w: c for c, names in VOCAB.items() for w in names}
    hits = total = 0
    purity = 0.0
    for slot in cs.slots:
        labelled = sum(slot.aliases.get(w, 0) for w in owner)
        if labelled:
            purity += max(
                sum(slot.aliases.get(w, 0) for w in VOCAB[c])
                for c in VOCAB) / labelled
    for names in VOCAB.values():
        for w in names:
            idx, _ = cs.nearest(ENC_CACHE[w])
            total += 1
            hits += idx is not None and owner[w] in [
                c for c, ns in VOCAB.items()
                if any(x in cs.slots[idx].aliases for x in ns)]
    return hits / max(total, 1), purity / max(len(cs.slots), 1)


def step(server, everyone):
    """One federated round: uplink -> aggregate -> broadcast -> adopt."""
    server.aggregate([c.send() for c in everyone])
    frame = server.broadcast()
    for c in everyone:
        c.receive(frame)


def show(tag, server):
    s = snapshot(server)
    hits, pur = quality(server)
    print(f"{tag:<20} slots={s['n']}  Hits@1={hits:.3f}  purity={pur:.3f}  "
          f"mass={s['mass']}  evidence={s['evidence']}")
    return s


def build(min_evidence=2, novel_word=None):
    """base cohort, then the late synonym, then optionally the newcomer.

    ``min_evidence`` huge disables the relational veto (it gates on
    ``sum(relation_counts) >= min_evidence``), isolating the mint path.
    """
    torch.manual_seed(0)
    srv = AlignmentServer(tau=0.4, min_evidence=min_evidence)
    base = base_clients()
    step(srv, base)
    late_c = client_for("D", {**{k: v[1] for k, v in VOCAB.items()},
                              "DRONE": LATE_SYNONYM})
    step(srv, base + [late_c])
    everyone = base + [late_c]
    if novel_word is not None:
        everyone = everyone + [client_for(
            "E", {**{k: v[1] for k, v in VOCAB.items()}, "DRONE": novel_word})]
        step(srv, everyone)
    return srv, everyone


def main():
    print("phase 1 — static re-sends: is the state a fixed point?")
    torch.manual_seed(0)
    server = AlignmentServer(tau=0.4)
    clients = base_clients()

    everyone = clients
    step(server, everyone)
    baseline = show("  round 1", server)
    assert baseline["n"] == 4, baseline
    assert all(m == 3.0 for m in baseline["mass"]), baseline

    for rd in range(2, N_STATIC_ROUNDS + 1):
        step(server, everyone)
        s = show(f"  round {rd}", server)
        assert s == baseline, f"round {rd} drifted:\n  {baseline}\n  {s}"
    print(f"  -> byte-identical state across {N_STATIC_ROUNDS} rounds: "
          f"{baseline['n']} slots, mass {baseline['mass']}\n")

    print("phase 2 — late synonym arrives: attach, not mint")
    # D is a newcomer whose DRONE word is a synonym nobody has used yet;
    # its other three words duplicate B's, which must be a no-op on aliases.
    late = client_for("D", {**{k: v[1] for k, v in VOCAB.items()},
                            "DRONE": LATE_SYNONYM})
    everyone = clients + [late]
    step(server, everyone)
    s = show("  + rotorcraft", server)
    assert s["n"] == 4, f"late synonym minted instead of attaching: {s}"
    assert any(LATE_SYNONYM in a for a in s["aliases"]), s
    slot = next(i for i, a in enumerate(s["aliases"]) if LATE_SYNONYM in a)
    dupes = [s["mass"][i] for i in range(s["n"]) if s["mass"][i] > 4.0]
    assert not dupes, f"duplicate words moved a prototype: {dupes}"
    print(f"  -> attached to slot {slot} ({s['labels'][slot]}); "
          f"still {s['n']} slots, mass {s['mass']}\n")

    # doc §7.2 "mint-under-drift": the phase-2 attach moved the drone
    # prototype far enough to change a later word's decision.
    drifted = server.concepts.nearest(encode_fn(["turbine"])["turbine"])[1]
    assert drifted <= 0.4, f"expected drift to pull turbine inside tau: {drifted}"
    print(f"  drift check: 'turbine' is now {drifted:.3f} from the drone "
          f"prototype (<= tau) — it would now attach, not mint\n")

    print("phase 3 — mint path in isolation (veto disabled)")
    srv_off, ev_off = build(min_evidence=10**6, novel_word=LATE_NOVEL)
    s3 = show(f"  + {LATE_NOVEL}", srv_off)
    assert s3["n"] == 5, f"unrelated word did not mint: {s3}"
    assert any(LATE_NOVEL in a for a in s3["aliases"]), s3
    print(f"  -> minted its own slot; {s3['n']} slots, purity "
          f"{quality(srv_off)[1]:.3f}\n")

    print("phase 4 — same newcomer, veto enabled")
    srv_on, ev_on = build(min_evidence=2, novel_word=LATE_NOVEL)
    s4 = show(f"  + {LATE_NOVEL}", srv_on)
    assert s4["n"] == 4, f"expected the veto to absorb the newcomer: {s4}"
    absorbed = next(i for i, a in enumerate(s4["aliases"]) if LATE_NOVEL in a)
    print(f"  -> FINDING: the veto folded an unrelated concept into slot "
          f"{absorbed} ({s4['labels'][absorbed]}). tau_wide defaults to "
          f"2*tau = 0.8,")
    print("     so the semantic guard does not block a move that tau alone")
    print("     would have refused. Invisible at 2 rounds: the veto only")
    print("     arms once enough relational evidence exists.\n")

    print("phase 5 — re-send after injections: still idempotent")
    everyone = ev_off
    frozen = snapshot(srv_off)
    for _ in range(2):
        step(srv_off, everyone)
    after = snapshot(srv_off)
    assert after == frozen, f"post-injection re-send drifted:\n{frozen}\n{after}"
    print(f"  -> stable at {after['n']} slots across re-sends\n")

    print("PASS — fixed point over 6 static rounds; late synonym attached; "
          "novel word mints when the veto is off;")
    print("       veto over-merge reproduced in phase 4 (see above).")


if __name__ == "__main__":
    main()
