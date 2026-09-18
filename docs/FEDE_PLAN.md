# FedE-based ASH — v2 Implementation Plan (pure federated KGE)

This document is the governing plan for the **from-scratch v2** of ASH: a clean
rewrite of the sharing stack around **pure FedE** (IJCKG 2021, Chen et al.,
zjukg/FedE). It replaces the graph-retrieval approach of v1 entirely.

Status: plan draft — no implementation until steps are signed off.

## 1. What "pure FedE" means here

Following FedE exactly:

- **Each client owns a private local KG** (its own extracted triples) and
  trains a knowledge-graph embedding (KGE) model on it.
- **Relations are private and never shared.** Only **entity embeddings** (plus
  which entities the client has — the frequency mask) leave the client.
- **Server aggregates entity embeddings** per round (frequency-masked weighted
  mean) and broadcasts the global entity table back. Clients keep training on
  the aggregated embeddings.
- **The server never sees a triple.** Privacy = no facts, no relations, no raw
  observations; only latent vectors and entity-name alignment cross the wire.

Our task framing of the v2 program:

> Can heterogeneous agents coordinate in a shared world when the *only*
> cross-agent knowledge transfer is a federated entity-embedding geometry —
> no facts, no relations, no observations?

This is the privacy-maximal end of the spectrum. v1 shared triples; v2 shares
nothing but geometry ("latent transfer"). **"See if it works" = whether latent
transfer alone improves task performance (orders/ep) over independent agents.**

The HippoRAG-style synonymy layer (embedding-similarity entity resolution
across LLM-emergent surface forms like `battery_low`/`low_battery`) is **Phase
2**, the novelty phase, folded in only after plain FedE is measured.

## 2. Architecture

```
        episode (shared HeMAC world)
                   │
    ┌──────────────┼──────────────┐
    │              │              │
 Observer      Quadcopter    Provisioner
    │              │              │
 LLM agent   act via own local KG + federated geometry
    │              │              │
    └──────────────┼──────────────┘
                   │
      round end: extract triples → private local KG
                   │
      local KGE training (private relations + pulled global entities)
                   │
      send: entity embeddings + entity frequency mask  (NO triples)
                   │
                   ▼
              Federated Server
        registry (concept→id) + global entity table
        aggregation (FedE formula) → next broadcast
```

Round loop (alternating, standard FedE):

```
1. broadcast global entity table E_g to all clients
2. episode: each client acts using (private local KG, private relations,
   global entity table from the PREVIOUS round)
3. each client: extract new triples → append to private local KG
4. each client: local KGE training (few epochs, starts from E_g)
   → sends updated E_i + entity frequency mask
5. server: register new concepts, grow table (uniform init), aggregate
6. next round → 1
```

Act-time retrieval (Step 4) uses the last aggregated geometry; training happens
once per round per client, never at act time.

## 3. Definitions (FedE, reproduced faithfully)

Let `d = hidden_dim`, `γ = gamma`, `ε = epsilon`.

- **Embedding range**: `r = (γ + ε) / d`. Entity and relation embeddings are
  initialized `U(-r, r)`.
- **TransE score** (first model): `score(h,r,t) = γ − ‖h + r − t‖₁`.
- **Negative sampling**: for each positive triple `(h,r,t)`, sample negatives
  uniformly over the global entity set, filtered against the client's own
  true tails for `(h,r)` (closed-world mask).
- **Self-adversarial loss** (FedE's exact form):
  - `neg_loss = softmax(-neg_scores × adv_temp).detach() · logsigmoid(-neg_scores)` (summed per triple)
  - `pos_loss = logsigmoid(pos_score)`
  - `loss = -(pos_loss.mean() + neg_loss.mean()) / 2`
- **Optimizer**: Adam over client's `[rel_embed, ent_embed]`; `local_epochs`
  epochs per round, full-batch at our scale.
- **Aggregation** (server, per entity `e`):
  - `mask[i,e] = 1` if client `i` owns `e`, else `0` (from freq mask)
  - `w[i,e] = mask[i,e] / Σ_i mask[i,e]`
  - `E_g[e] = Σ_i E_i[e] · w[i,e]`  (mean over clients that own `e`)

**Extensions to FedE (only where our setting differs)**: (a) the entity
vocabulary is **emergent and grows** — the server registry appends new concept
strings each round and initializes new rows uniformly; (b) client relation
tables grow per client as new predicates appear (private, never aggregated);
(c) alignment is **exact-string** in Phase 1 — cross-client overlap is
measured, not assumed (Phase 2 adds synonymy resolution).

## 4. Repo reset — keep / delete inventory

Start the v2 tree clean. Backup on GitHub (origin/master) is the safety net.

| Path | Disposition | Notes |
|---|---|---|
| `src/ash/triple.py` | **keep** (slim) | `Triple`, dedup key, render. Kinds kept as annotations of private facts (analysis only). |
| `src/ash/envs/` | **keep** | `AgentEnv`, `Transition`, `lazy_load`; `hemac.py` adapter + role semantics + `obs_query`. Unchanged. This is the environment, not the mess. |
| `src/ash/core/extractor.py` | **move** → `ash/knowledge/extractor.py` | KGExtractor (LLM) + rule-based console alternative. Keep as-is. |
| `src/ash/core/knowledge_graph.py`, `core/embedder.py` | **delete** | v1 retrieval machinery (nomic embedder, hop expansion, fact scoring). Pure FedE needs neither. |
| `src/ash/core/agent.py` | **rewrite** → `ash/agent.py` | LLM policy: semantics + query + **new FedE retrieval** (Step 4). |
| `src/ash/fl/` (simulation federation, sim_server, sim_client) | **delete** | Replaced by `ash/federated/` (Step 3/5) + `ash/knowledge/` (Step 2). |
| `src/ash/compare.py` | **delete** | Replaced by slim protocol runner in `ash/main.py` (Step 6). |
| `src/ash/utils/visualize.py` | **delete** (re-add if needed) | GIF capture can return as a flag once the base works. |
| `src/ash/utils/settings.py`, `main.py`, `baseline.py`, `utils/quiet.py` | **keep / slim** | Baseline (independent control) stays. Settings restructured (`federated.kge` block). |
| `docs/RESEARCH_PLAN.md` | **superseded** | Header note → points to this doc. Remove, else the old ladder/H0–H4 program is inert clutter. |
| `claude.md`, `docs/IMPLEMENTATION_PLAN.md` | **update** | Point at v2 program; strip v1-only machinery description. |

## 5. Implementation steps (one at a time, each with an acceptance check)

### Step 1 — KGE core (`ash/knowledge/kge.py`, ~180 lines, torch CPU)
- `KGEModel`: TransE (L1) + ComplEx (reserved, config `model`); forward for
  positive and negative batches.
- Self-adversarial negative-sampling loss; `train_one_batch`.
- `LocalTrainer`: Adam over `[rel_embed, ent_embed]` for `local_epochs`, given
  triples (global-id ints), the client's `hr2t` mask table, and the pulled
  global entity table base.
- **Acceptance (`demo()` self-check)**: tiny synthetic KG (e.g.
  `(a,r,b),(b,r,c)`); after training, `score(a,r,c)` (transitive, never
  observed) rises; loss decreases over epochs. No network, no LLM.

### Step 2 — Private local KG (`ash/knowledge/kg.py`)
- `LocalKG`: dedup by `(s,p,o)` key with confidence list (reuse `Triple`,
  `merge`); concept→local-entity id and predicate→local-rel-id maps;
  `hr2t` built for negative masks.
- Pathway: `transitions → extract triples → LocalKG`.
- **Acceptance**: `demo()` — feed fabricated transitions, extraction (rule
  variant), assert dedup, id mapping, `hr2t` mask correctness.

### Step 3 — Federated server + aggregation (`ash/federated/server.py`)
- `FedServer`: global `registry: concept→id` (appends on new concepts,
  uniform-init new rows), global entity table `E_g`, `broadcast()` /
  `aggregate(E_i, freq_i)`, FedE aggregation formula. **No relations, no
  triples stored.**
- Server registry mapping needs client-side concept strings — the client sends
  `(concept, embedding)` per owned entity; the server aligns by exact string.
- **Acceptance (`demo()`/script)**: build 2 synthetic overlapping KGs, run
  several FedE rounds, assert: aggregation formula is exact on a hand-computed
  case; new concepts register; **isolation vs FedE** link-prediction MRR
  (filtered tail ranking, FedE's own eval) visible — FedE ≥ isolation. This is
  the Tier-1 "does FedE work" gate. If it fails here, stop.

### Step 4 — Act-time retrieval from geometry (`ash/agent.py`)
The crux. Agents never see other clients' facts; they inject their own. Two
signals:
1. **Local re-rank**: the agent's own local-KG facts, scored by KGE
   plausibility under the **global** entity embeddings + its **private**
   relations — a fact that is geometrically consistent with the community
   space ranks up. (Latent consensus pulls the agent's own knowledge.)
2. **Completion candidates**: for the query's seed entities and the agent's
   private relations, predict plausible tails/heads
   (score all entities for `(seed, r, ?)` / `(?, r, seed)`), rendered as
   candidate facts — knowledge the agent never observed, inferred from the
   federated geometry.
- Merge, rank (score, then confidence), top-k, inject into the LLM prompt.
- `obs_query` (existing adapter fn) stays the query source.
- **Acceptance**: `demo()` on a synthetic 2-client KG where client B predicts
  a fact client A trained on (tail completion hits); print top-k injection.
  If completions are noise on tiny KGs, this step degrades to re-rank-only —
  a measured decision, not a silent fallback.

### Step 5 — Round loop & protocol runner (`ash/federated/round.py`, `ash/main.py`)
- `run_round`: broadcast → episode (agents act via Step 4) → extract → local
  train → aggregate; per-round logs (orders, reward, registry size,
  cross-client overlap, training loss).
- `run_protocol(seeds × rounds × arms)`: **independent** (no server) vs
  **FedE** (server on); orders/ep per the RESEARCH_PLAN protocol.frozen
  settings; results written to `outputs/` JSON + log.
- **Acceptance**: end-to-end run on HeMAC (rule extraction first, then LLM).

### Step 6 — Tier-2 experiment & decision gate
- Protocol: 5 seeds × 10 rounds × 60 cycles, paired (same world per seed),
  model/temp frozen. Primary metric orders/ep.
- **Decision**: FedE > independent on mean **and** ≥4/5 paired signs → latent
  transfer works → proceed to Phase 2 (synonymy/exact-alignment gap). Else →
  diagnose (overlap ratio, completion quality) before building more.

## 6. Risks & measured gates

- **Entity overlap across roles** (all clients must share concepts for
  aggregation to carry signal): measured per round as
  `|shared concepts| / |union|`; printed. If ~0, FedE has nothing to align —
  fix via shared-world vocabulary in extraction prompts before blaming KGE.
- **Tiny KG overfitting**: completions on 30–60 entities are noisy → Step 4
  re-rank-first ordering; keep `local_epochs` small (3–5).
- **Concept-string drift** (`corridor_west` vs `west_corridor`): Phase-1
  registry is exact-string; measured, and the Phase-2 synonymy layer is the
  known remedy. Not "rotting later" — it is the named novelty phase.
- **LLM extraction variance**: rule-based extraction stays available for cheap
  KGE iteration; LLM is the final setting.

## 7. What we deliberately removed from v1 (and why)

- KnowledgeGraph / hop-expansion / fact scoring — symbolic retrieval replaced
  by KGE geometry.
- nomic-embed-text embedder — no longer needed (no text-embedding retrieval).
- Ladder arms B2/B4/B5 (text/grammar/confidence) — replaced by the v2 Axis:
  `independent ↔ FedE (latent transfer)`.
- Confidence as a first-class shared quantity — confidence stays a *private*
  per-fact annotation feeding re-rank ordering; it is no longer the aggregation
  mechanism (the embedding geometry is).

## 8. Open decisions to confirm before Step 1

1. **Fresh tree**: delete v1 sharing stack per §4 and rewrite in place vs.
   create a parallel `v2/` package (recommend: rewrite in place, backup exists).
2. **Hypotheses**: my proposed v2 hypothesis set is `independent vs FedE`
   (latent transfer) first, then Phase-2 synonymy `exact-string vs resolved
   entities`. Acknowledge, or adjust.
3. **Completion in the loop**: keep Step-4 completion (agent fully
   geometry-driven) as the headline, or start re-rank-only? (recommend: build
   both in Step 4, measure, then decide — not pre-empted.)
4. **Relation privacy**: relations stay 100% private (FedE-faithful).
   Confirm this is the intended privacy bar, since it also means the server
   can never down-rank its own contradiction handling.