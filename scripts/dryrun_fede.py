"""Hand-walked FedE dryrun: tiny 4-dim example, every stage printed.

Three clients (observer/drone/provisioner), one observation each, then one
full FedE round (register -> broadcast -> pull -> train -> aggregate) with
real vectors you can verify by eye. Ends with the TransE readout: how a
relation vector + head entity infers the most plausible tail entity.

Run:  python scripts/dryrun_fede.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch

from ash.hemac.extractor import RuleExtractor
from ash.fede.client import FedClient
from ash.fede.server import FedServer
from ash.knowledge import KnowledgeGraph

torch.manual_seed(0)
D = 4                                    # hidden_dim: printable vectors


def v(x) -> str:
    return "[" + ", ".join(f"{float(z):+.2f}" for z in x) + "]"


# =====================================================================
# STEP 1 — EXTRACTION: where relations come from (NOT inferred)
# =====================================================================
print("=" * 72)
print("STEP 1  RuleExtractor: measured observation -> triples (conf 1.0)")
print("=" * 72)
ex = RuleExtractor(pois=[("target_1", 700.0, 600.0)])

# observer: target detected at (700,600); observer stands at (600,600)
obs_o = np.array([1000, 700, 600, 90, 600, 600, 0, 0, 0, 0, 0], np.float32)
t_o = ex.extract("observer", "observer_0", obs_o)
print("\nobserver obs -> ")
for t in t_o:
    print(f"   ({t.subject}, {t.predicate}, {t.object})")

# drone: charge 0.5; goal offset (10,20) -> L1 30 -> 'near'; base offset (-5,5)
# -> L1 10 -> 'at'; obstacle left/close; other drone at self-echo (dropped)
obs_d = np.array([10, 20, 0.5, -5, 5, 200, 3, 3, 3, 0, 0], np.float32)
t_d = ex.extract("drone", "drone_0", obs_d)
print("drone obs -> ")
for t in t_d:
    print(f"   ({t.subject}, {t.predicate}, {t.object})")

# provisioner: target seen at (700,600); roads east+north open; drone near
obs_p = np.array([700, 600, 30, 40, 1, 1, 0, 0], np.float32)
t_p = ex.extract("provisioner", "provisioner_0", obs_p)
print("provisioner obs -> ")
for t in t_p:
    print(f"   ({t.subject}, {t.predicate}, {t.object})")

print("""
Relation rules actually used (extractor.py, thresholds on MEASURED fields):
  drone distance  d = |goal_dx| + |goal_dy|  ->  at (d<20) / near (d<100) / far
  drone battery   charge_frac < 1/3 -> 'empty', <2/3 -> 'half', else 'full'
  observer/provisioner: absolute coords -> zone entity via 250-unit grid
Nothing here is learned. A relation NAME is a rule label; the vectors
attached to those names are learned later (STEP 3).""")

# =====================================================================
# STEP 2 — LOCAL KG: entity set = subjects + objects (predicates NOT entities)
# =====================================================================
kg_o = KnowledgeGraph(hidden_dim=D, embed_fn=None)
kg_d = KnowledgeGraph(hidden_dim=D, embed_fn=None)
kg_p = KnowledgeGraph(hidden_dim=D, embed_fn=None)
kg_o.add(t_o)
kg_d.add(t_d)
kg_p.add(t_p)

print("\n" + "=" * 72)
print("STEP 2  local KG bookkeeping")
print("=" * 72)
for kg in (kg_o, kg_d, kg_p):
    print(f"\n{[c.name for c in (FedClient('o', kg_o), FedClient('d', kg_d), FedClient('p', kg_p))] and ''}"
          f"entities: {kg.entities}")
    print(f"relation index (first-seen order): {kg._rel_ids()}")

# =====================================================================
# STEP 3 — THE Fede ROUND, one stage at a time
# =====================================================================
server = FedServer(hidden_dim=D)
c_o, c_d, c_p = FedClient("observer", kg_o), FedClient("drone", kg_d), FedClient("provisioner", kg_p)

print("\n" + "=" * 72)
print("STEP 3a  server.register(clients' entities): exact-string alignment")
print("=" * 72)
for c in (c_o, c_d, c_p):
    server.register(c.concepts)
for name, i in server.registry.items():
    print(f"   registry[{i:2d}] = {name}")
print("   NOTE: 'target' (drone/provisioner) and 'target_1' (observer) are TWO")
print("   different registry rows — alignment is by exact string, no aliasing.")

print("\n" + "=" * 72)
print("STEP 3b  broadcast -> clients adopt geometry (pull)")
print("=" * 72)
E_g, registry = server.broadcast()
for c in (c_o, c_d, c_p):
    c.pull(E_g, registry)
print(f"   every client's entity table resized to {E_g.size(0)} registry rows")
print("   uplink later = OWNED rows only, e.g. observer owns:",
      sorted(c_o.contribute().keys()))

print("\n" + "=" * 72)
print("STEP 3c  local TransE training: h + r  should approach  t")
print("=" * 72)
rel_d = kg_d._rel_ids()
h_i, r_i, t_true = kg_d.ids["drone_0"], rel_d["near"], kg_d.ids["target"]
row = kg_d.model.ent[t_true].detach()
before = float((kg_d.model.ent[h_i] + kg_d.model.rel[r_i] - row).detach().abs().sum())
print(f"   true triple (drone_0, near, target):  ||h + r - t||_1 before train = {before:.2f}")
losses_d = c_d.train(epochs=30)
after = float((kg_d.model.ent[h_i] + kg_d.model.rel[r_i] - kg_d.model.ent[t_true]).abs().sum())
print(f"   after 30 epochs:                      ||h + r - t||_1 = {after:.2f}"
      f"   (loss {losses_d[0]:.3f} -> {losses_d[-1]:.3f})")
print("   random-tail control: same h, r, t = 'up' (unrelated entity):")
wrong = float((kg_d.model.ent[h_i] + kg_d.model.rel[r_i] - kg_d.model.ent[kg_d.ids['up']]).detach().abs().sum())
print(f"                                         ||h + r - t||_1 = {wrong:.2f}  (stays high)")

print("\n" + "=" * 72)
print("STEP 3d  server aggregate: per-entity MEAN over clients that own it")
print("=" * 72)
losses_o = c_o.train(epochs=5)             # every client trains locally,
losses_p = c_p.train(epochs=5)             # THEN contributes (real round order)
contribs = [c.contribute() for c in (c_o, c_d, c_p)]
server.aggregate(contribs)
zone = "zone_2_2"                     # owned by BOTH observer and provisioner
rows = [c.contribute()[zone] for c in (c_o, c_p) if zone in c.contribute()]
g = server.E_g[server.registry[zone]]
print(f"   '{zone}' owned by 2 clients (rows differ after local training):")
for c in (c_o, c_p):
    print(f"     {c.name:11s} row: {v(c.contribute()[zone])}")
print(f"     global mean: {v(g)}   (elementwise mean of the two rows above)")
solo = "target_1"
print(f"   '{solo}' owned by 1 client -> own row adopted unchanged: "
      f"{v(server.E_g[server.registry[solo]])}")

# =====================================================================
# STEP 4 — READOUT: trained relation vectors + head entity -> infer tail
# =====================================================================
print("\n" + "=" * 72)
print("STEP 4  _infer_facts: for each TRAINED relation p and each seeded head h,")
print("        score EVERY registry entity t with  gamma - ||h + r_p - t||_1;")
print("        argmax tail = inferred fact, confidence = max_score / gamma")
print("=" * 72)
print(f"   trained relations on drone client: {sorted(kg_d._trained_rels)}")
heads = {"drone_0": kg_d.ids["drone_0"]}
tails = torch.arange(kg_d.model.ent.size(0))
inv = {i: n for n, i in kg_d.registry.items()}
for p in ("near", "at"):
    r = rel_d[p]
    sc = kg_d.model.tail_scores(torch.tensor([heads["drone_0"]]),
                                torch.tensor([r]), tails)[0]
    sc[heads["drone_0"]] = float("-inf")             # no self-loops
    top = torch.topk(sc, 5)
    print(f"\n   (drone_0, {p}, ?)  candidate scores (higher = more plausible):")
    for s, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"     {s:6.2f}  -> {inv[i]}")
    c_ = max(float(sc.max()), 0.0) / kg_d.gamma
    print(f"     inferred: (drone_0, {p}, {inv[int(sc.argmax())]})  conf {min(c_, 1.0):.2f}"
          f"   [threshold: conf > 0.3]")

facts = kg_d.query([*t_d[:2]], readout=True)
print("\n   full query() output for the drone (PPR-ranked own facts + readout):")
for t in facts:
    print(f"     ({t.subject}, {t.predicate}, {t.object}) conf {t.confidence:.2f}")

print("\n" + "=" * 72)
print("KEY POINT: relations are never inferred FROM entities.")
print("  - their NAMES are rule labels fixed at extraction")
print("  - their VECTORS are learned next to the entity vectors (STEP 3c)")
print("  - at readout the direction is: (head, known relation) -> unknown TAIL")
print("  - relation vectors stay 100% private except the 3 lexicon verbs;")
print("    the server aligns and averages ENTITY rows only (exact strings).")
print("=" * 72)
