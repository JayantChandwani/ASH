# kg-v3 — Federated Construction of a Consensus-Aligned Knowledge Graph

**Status**: design doc (plan M3 prerequisite; absorbs H2/H3-v2/H3-scale design
obligations). Supersedes FedE-as-mechanism; FedE remains a baseline arm.

## 0. Motivation — measured failures of the current design

Three probe measurements on the Sep-2026 federation checkpoint
(`outputs/fede_100_ckpt.pkl`, round 99, 36 entities, scripts in
`scripts/analyze_fede_alignment.py` lineage):

1. **FedE's aligned geometry does not support cross-client retrieval.**
   Scoring `(drone_0, near, ?)` on the *global* entity table returns
   `base, drone, drone_1, ...` — the true tail `target` ranks **18/36**.
2. **Identity alignment is trivially correct but semantically empty**:
   the exact-string registry matches rows, and same-concept rows are
   directionally identical (cos ≈ 1.0) — because clients *pull* the global
   table each round and a 5-epoch training burst barely diverges. The blend
   hides the disagreement instead of resolving it.
3. **But the latent space carries recoverable signal**: purely geometric
   leave-one-out matching across clients recovers same-concept
   correspondences at **16/19 (84%)** against a 3% random baseline — without
   any strings. Related-but-distinct concepts sit at 0.77–0.78 vs a 0.43
   random-pair mean: separable, but crowded (many false near-neighbours
   within cosine 0.78 of `target`).

Conclusion: latent-geometry sharing (FedE) transports *some* semantic signal
but has no mechanism to decide correspondence, resolve conflicts, or forget.
kg-v3 adds exactly those three mechanisms, as *learned alignment over a
fixed, shared relation frame*.

## 1. Architecture overview

```
                    ┌──────────────────────────────────────────┐
                    │  SHARED (server, anonymous — no strings) │
                    │  - relation classes (protocol constants) │
                    │  - global concept table G (K rows)       │
                    │  - relation scorer P(r | q_s, q_o)       │
                    │  - belief store per concept (evidence    │
                    │    logs, truth discovery, decay)         │
                    └────────────▲─────────────▲───────────────┘
                     mapped triples,       updated table + scorer
                     no names, no raw data        │
        ┌──────────────────┘           ┌───────────┴────────────┐
        │ agent A                      │ agent B                │
        │ local KG (own names)         │ local KG (own names)   │
        │ encoder fθ: e → q over K     │ encoder fθ'            │
        │ extractor (LLM offline →     │                        │
        │  distilled fast online)      │                        │
        └──────────────────────────────┴────────────────────────┘
```

Fixed **relation set** (closed enum, protocol constant) — the coordinate
axes of the space; nothing in training ever moves them. **Concept table**
`G ∈ R^{K×d}`: one anonymous row per world concept — the thing being solved.
Per-agent **encoder** `fθ` maps local entities (text description + local
context) onto rows of `G` as a soft assignment

```
q_i = softmax(fθ(BERT(e_i)))  ∈ Δ^{K-1}
```

Two requirements, two losses, one alternating sync loop (§3):

- **R-1 (local→global)**: equivalent local entities across agents produce
  converging assignments (`q_low_battery ≈ q_low_power`) — enforced by
  `L_entity` + the pooled `L_relation`.
- **R-2 (global→relations)**: global concept rows are structured *by the
  relations* — `P(r | q_s, q_o)` must be high for the world's true triples.
  The table is fitted on **belief-fused** evidence from all clients, never
  on any single agent's view.

The two stages alternate (E/M): soft assignments are the E-step; refitting
`G` + scorer on the fused stream is the M-step. Alignment is not a separate
stage — it *is* the coupled optimisation.

## 1. Global relation set (final, v1)

Fixed, closed, environment-agnostic; relations are the scorer's class list
(protocol constants — never learned, never moved). **Final set — decided
2026-09-23, no extensions:**

```
CAUSES  PREVENTS
REQUIRES  DEPENDS_ON  ENABLES
RECOMMENDS  AVOIDS
ASSOCIATED_WITH  CONFLICTS_WITH
PART_OF
```

Kind mapping (Axis-2 taxonomy, predicate→kind):

| relations | kind | role |
|---|---|---|
| REQUIRES, DEPENDS_ON, ENABLES, PART_OF | environmental | task structure, affordances |
| CAUSES, PREVENTS | environmental / strategic | world dynamics; how-to consequences |
| RECOMMENDS, AVOIDS | strategic | the shared-lexicon verbs (already federated in kg-v2) |
| ASSOCIATED_WITH | generic | the copula: co-occurrence, episodic anchors |
| CONFLICTS_WITH | meta | first-class contradiction assertion between *claims* |

**Mapping the current extractors into the 10 (states-as-entities).** With
no state/location/episodic relations, the semantic richness that used to
live in predicates moves into the *entity layer* — states are concepts:

| old HeMAC predicate | kg-v3 encoding |
|---|---|
| `located_in` (target, zone_2_2) | `(target, PART_OF, zone_2_2)` |
| `charge` (drone_0, half) | state-as-concept: `(drone_0, ASSOCIATED_WITH, low_battery)` — and strategic edges attach to it: `(low_battery, REQUIRES, return_to_base)` |
| `heading` (target, north) | `(target, ASSOCIATED_WITH, heading_north)` |
| `detects` (observer_0, target) | `(observer_0, ASSOCIATED_WITH, target)` — episodic-ness lives in the belief store's round-stamped evidence, not the relation name |
| `near`/`at`/`far` | `(X, ASSOCIATED_WITH, Y)` with confidence carrying the distance gradation |
| `can_go` (road, east) | `(road_segment, ENABLES, go_east)` |
| `carries` | `(drone_0, ASSOCIATED_WITH, carrying_target)` |
| `recommends`/`avoids`/`requires_first` | `RECOMMENDS`/`AVOIDS`/`REQUIRES` (unchanged) |

Consequences to note: (a) the belief store carries the temporal dimension
(every claim is round-stamped) — the relation names can afford to be
timeless; (b) `ASSOCIATED_WITH` is the copula and will be the
highest-frequency class — the scorer must handle class imbalance; (c)
concept-minting pressure increases (states-as-entities grow the table
faster), which strengthens the minting/splitting policy requirements
(§2).

## 2. Concept table (K, minting, splitting)

- Over-parameterised start: K rows, most unoccupied (e.g. K = 128 at d = 64).
  **Note**: states-as-entities (§1) raise minting pressure — the table
  grows with every distinct state a client names, so the minting policy
  and occupancy telemetry are not optional polish here; they are
  load-bearing for the growth experiments (H3-scale).
- **Minting**: an entity whose best-row fit is above the assignment bar but
  whose row is unoccupied claims the row (new concept).
- **Occupancy telemetry**: rows with no attached evidence for R rounds are
  candidates for reassignment (the growth-control mechanism, H3-scale).
- **Splitting (open problem)**: when a concept's accumulated evidence
  clusters into ≥2 incompatible relational groups (measured by scorer
  disagreement), split the row. Deferred to a kg-v3.1 revision; until then
  conflicting evidence at one row is *logged* (contradiction events are
  visible, never silently blended).

## 3. Losses

### 3.1 L_entity — assignment/contrastive (R-1)

```
L_entity = L_CE(q_i, π*)                      for known/anchor pairs
         + InfoNCE(q_i, q_j⁺, {q_j⁻})         for co-occurrence pseudo-pairs
```

Supervision sources, in strength order:
- **Protocol anchors** (`drone_0`, `base`, `target`, charge levels): exact
  assignments by construction (the extraction prompt instructs the LLM to
  reuse protocol names for protocol entities). Strongest, cheapest signal;
  also pins the table's gauge (symmetry-breaking).
- **Co-occurrence pseudo-pairs**: entities of different agents appearing in
  matching relational neighbourhoods in the same round — weak, heuristic.
- The design claim under test: **most alignment emerges from pooled
  `L_relation` consistency alone**; `L_entity` is a warm start.
  → ablation: `L_entity` off, does relational consistency still align?

### 3.2 L_relation — pooled relational consistency (the alignment teacher)

```
L_relation = − log P(r | q_s, q_o)            for every mapped local triple
```

The scorer reads the *assigned* global concept pair and predicts the
relation class. Because it is trained on **all agents'** mapped triples,
an assignment that disagrees with everyone else's evidence is penalised —
this is the consensus coupling that makes independently trained encoders
converge on one assignment (agent-local consistency is not enough; pooled
consistency is). Replaces kg-v2's TransE readout for retrieval (§5).

### 3.3 Regularisers

```
L_unif  : uniformity over {q_i} anchored at distinct role profiles
          (anti-collapse; the FedE-mush lesson as an explicit term)
L_ent   : entropy annealing on q — high-entropy (exploratory) at round 0,
          annealed toward confident assignments as evidence accumulates
```

Total: `L = L_entity + λ₁ L_relation + λ₂ L_unif + λ₃ L_ent`.

## 4. Sync loop (per round; E/M coordinate descent)

```
1. clients: extract local triples (fixed relations); compute q_i
   against the current (frozen) frame snapshot; submit mapped triples
   (concept-idx, r, concept-idx, conf, round) — optionally DP-noised.
   Mapper weights never leave the client.
2. server: append evidence to per-concept belief logs; run truth
   discovery (source-reliability estimation over conflicts); decay
   stale evidence; produce the fused fact stream.
3. server: re-fit G rows + scorer on the fused stream (M-step).
4. broadcast new frozen snapshot; clients re-train f against it.
```

Frame versioning: clients train against **frozen snapshots** (EMA of the
table), never a moving target per step. Mapper version skew across agents
is tolerated: each agent needs only its own map *into* the space; the
pooled scorer absorbs residual disagreement.

## 5. Belief store (RQ-2's mechanism surface)

Per concept: evidence log `(source-pseudonym, round, confidence, claims)`.
Policies under test (H3-v2 experimental variable, replacing the hard-coded
`merge()`):

| policy | rule |
|---|---|
| mean (baseline) | confidence-weighted average (kg-v2 status quo) |
| recency | exponential decay on evidence age |
| truth discovery | CRH-style iterative source-reliability estimation |
| evidence-count | majority/quorum with minimum-evidence gating |
| CI | covariance-intersection fusion (for any latent component) |

Contradictions are **events** (same concept, incompatible claims) that
trigger reliability updates — never blended silently. Contradiction
density itself is a signal (recorded, not resolved away).

## 6. Privacy contract (RQ-P)

- Leaves the client: mapped triples (opaque concept indices, relation
  class, confidence, round); no names, no raw observations, no mapper
  weights, no gradients.
- Share-time abstraction: the extraction prompt + filter enforce
  coarse-graining of literals (numbers → bins, IDs → protocol names,
  timestamps → round index); the **leak audit** (§5.4 of the plan) checks
  every submitted item against the sender's raw state — load-bearing here
  because the relation set is closed but entity strings are free.
- DP-noise on submitted confidences/vectors: mechanism candidate (H4).
- The server's global graph is **anonymous**: it knows relational
  signatures of concepts, never their names. Interpretation is per-agent
  (each agent renders its own subgraph in its own vocabulary).

## 7. Retrieval (RQ-3, server-side for the first time)

The fitted scorer *is* the query interface: "facts relevant to concept c"
= rank mapped triples / beliefs by `P(r | c, ·)` fit. Query-driven
subgraph retrieval per (role, situation) — no prompt dumps; oracle-scored
precision per AgentsNet round / τ² task (impossible under kg-v2's
client-side blind retrieval).

## 8. Evaluation contract

- **Alignment accuracy**: agents mapping the same real-world entity to the
  same concept row (AgentsNet-het: true node identity; τ²: DB entities).
- **Relation-prediction accuracy**: held-out triples, per client and pooled.
- **Retrieval precision@k** vs oracle (RQ-3).
- **Downstream**: H0-v2 ladder (sharing vs independent on the primary metric).
- **Mush telemetry**: nearest-neighbour collision rates, concept-occupancy
  distribution, assignment-entropy over rounds.

## 9. Validation plan

**V1 (checkpoint mini-experiment, pre-build gate).** Train `fθ` + scorer on
the saved federation checkpoint (3 client KGs, pooled triples) with
3.1–3.3 (anchors as supervision; string-identities held out); measure
held-out assignment accuracy + relation-prediction accuracy. Gate: ≥ 80%
held-out alignment and relation-prediction materially above the majority
class — else revise the encoder/loss before any new environment build.

**V2 (AgentsNet-het, M0-het)**: role-partitioned episodes; alignment
accuracy vs node oracle per round; corruption-injection sweeps (H3-v2);
growth curves (H3-scale).

## 10. Relationship to prior arms

- **FedE (mean-over-owners)**: baseline fusion arm — the thing kg-v3 must
  beat on oracle-scored alignment + retrieval.
- **kg-v2 (lexicon)**: RECOMMENDS/AVOIDS survive as classes; the lexicon
  concept is subsumed (relations are protocol constants now).
- **H4 frontier**: sharing channel becomes an arm variable (latent
  geometry vs explicit belief-graph), measured by the leak audit.

## 11. Open problems (explicitly deferred)

1. Concept **splitting** (v3.1): a merged concept whose evidence forks.
2. Mapper **confident wrongness**: stale local facts map confidently to
   stale centroids; mitigated by belief-level re-examination, not by the
   encoder (re-examination is a belief-store property).
3. **K policy** under adversarial entity inflation (flooding the table).
4. Cross-environment concept reuse (task-agnostic claim, RQ-1/M7).
