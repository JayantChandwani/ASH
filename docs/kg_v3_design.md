# kg-v3 — Federated Construction of a Consensus-Aligned Knowledge Graph

**Status**: v1 draft (simplified 2026-09-23 — we go slowly; nothing is
pre-emptively added without a test that shows the need).
Supersedes FedE-as-mechanism; FedE remains a baseline arm
(`fede/` package). Implementation: `global_alignment/` package.

## 0. Why (measured, not assumed)

Probes on the Sep-2026 HeMAC federation checkpoint
(`scripts/analyze_fede_alignment.py` lineage):

1. FedE's global table does not support cross-client retrieval: scoring
   `(drone_0, near, ?)` on the *global* table puts the true tail `target`
   at rank **18/36**.
2. Identity alignment is trivial (exact-string registry) but semantically
   empty — the per-round blend hides disagreement instead of resolving it.
3. Yet the latent space carries recoverable signal: purely geometric
   matching across clients recovers same-concept pairs at **16/19 (84%)**
   vs 3% random.

Conclusion: latent-geometry sharing transports signal but decides
*nothing* — no correspondence, no conflict resolution, no forgetting.
kg-v3 adds those decisions as learned alignment over a fixed relation
frame.

## 1. Architecture (one diagram, no more)

```
        ┌───────────────────────────────────────────┐
        │ SHARED (server, anonymous — no strings)   │
        │ relation classes (10, protocol constants) │
        │ concept table G (K anonymous rows)        │
        │ scorer P(r | q_s, q_o)                    │
        │ belief store (evidence + majority vote)   │
        └────────────▲──────────────▲───────────────┘
          mapped triples        updated frame
        ┌───────────┘                  └────────────┐
   client A                                    client B
   local KG (own names)                        local KG (own names)
   encoder fθ: e → q over K                    encoder fθ'
```

- **Relations are fixed** (10 classes — the coordinate axes; nothing in
  training moves them). Legacy predicates map in via
  `relations.relation_from_local` (states-as-entities: state richness
  lives in the concept layer, e.g. `low_battery`).
- **Concept table**: K anonymous rows; attach-within-tau, mint new rows,
  prune idle rows.
- **Encoder** (per client, weights never leave): `q_i = softmax(fθ(e_i))`
  over the K concepts.

## 2. The two losses (v1 — everything else deferred)

```
L_entity   : for entities with known global assignment (protocol anchors,
             pseudo-pairs): cross-entropy(f(e), concept)
L_relation : for every mapped triple: −log P(r | q_s, q_o)
             trained on ALL clients' mapped triples — pooled relational
             consistency is the alignment glue: an assignment that
             disagrees with everyone else's evidence is penalised, so
             independently trained encoders converge on one map.
```

`L = L_entity + λ · L_relation`

**Not in v1** (deferred until a test shows the need — see §6):
anti-collapse uniformity, entropy annealing, confidence weighting,
alternative fusion policies. (FedE's unused confidence field is the same
cautionary tale.)

## 3. Belief store (v1: majority)

Per (concept, relation): evidence log `(source pseudonym, round, object)`.
Current belief = **majority vote across distinct sources** with an
agreement fraction. Conflicts are first-class events (never blended).
Policy variants (recency, truth discovery, quorum gating) are deferred to
H3-v2 experiments — when the oracle exists to score them.

## 4. Sync loop (E/M, one round per sync)

```
1. clients: extract local triples → attach via their encoder → submit
   mapped triples (concept idx, relation, concept idx, source)
2. server: append evidence; conflicts logged; majority-fuse
3. server: refit scorer (M-step) on the fused stream
4. broadcast frame; clients re-fit their encoders
```

## 5. Privacy (RQ-P)

Leaves the client: mapped triples over opaque concept indices — no names,
no raw observations, no weights, no gradients. Names live per-client
(each agent renders the shared graph in its own vocabulary). Leak audit
(§5.4 of the plan) checks every submitted item against the sender's raw
state — load-bearing because entity strings are free-form even though
relations are fixed.

## 6. Retrieval (RQ-3)

The fitted scorer is the query interface: facts around a concept, ranked
by `P(r | c, ·)` fit — server-side and oracle-scoreable for the first
time.

## 7. Validation

**V1 (gate, before AgentsNet-het KG integration)**: train `fθ` + scorer on
the saved HeMAC federation checkpoint (`outputs/fede_100_ckpt.pkl`, 3 role
KGs, pooled triples) with exactly these two losses; hold out the
string-identity entities as ground truth; gate = held-out alignment
accuracy ≥ 80% and relation prediction above majority class.

**V2 (AgentsNet-het)**: role-partitioned episodes; alignment accuracy vs
node oracle per round; corruption sweeps (H3-v2); growth curves
(H3-scale).

## 8. Explicitly deferred (revisit with tests, not speculation)

- Anti-collapse uniformity term, entropy annealing
- Confidence fields / weighting (adds no signal today)
- Fusion-policy zoo (recency / CRH / quorum) — needs an oracle to score
- Concept splitting; K-flooding defences; cross-environment reuse
- DP noise on submitted items
