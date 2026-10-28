# FUTURE PLAN

Date: 2026-07 (living document; update as gates pass)

## 1. Thesis (one sentence)

> When a team of LLM agents each hold a different piece of the answer, sharing small typed
> facts through one shared store lets them solve the task together at a fraction of the
> communication cost of sharing raw text — and the store stays correct when some agents
> extract badly.

Three measurable claims:
- **C1 (efficiency):** same task success at a large fraction fewer bytes than text-based sharing.
- **C2 (federation):** no quality loss from not pooling — matches the centralized ceiling.
- **C3 (robustness):** under noisy extraction, protocol-level checks (types, corroboration)
  keep the shared store near-exact without per-fact LLM validation.

Everything else in this doc serves those three claims.

## 2. Environments (build order = risk order)

| # | Environment | Role | Status |
|---| --- | --- | --- |
| 1 | AgentsNet vertex cover (+ matching) | controlled setting | built; needs the fixes in §6 |
| 2 | ALFWorld | embodied, cheap; invented Scout/Executor split | parked until Gate 1 passes |
| — | τ²-bench (telecom, per-subsystem agents) | follow-up paper extension | future work |

Rationale: each covers a different action-space family (graph games, embodied household,
dialogue+tools). τ²-bench needs a strong LLM user simulator and pass^k-sized repeats;
wrong cost/benefit for this paper.

Scout/Executor split in ALFWorld mirrors AgentsNet roles — same role-partition
methodology, stated openly in the paper.

### Decision gates

- **Gate 1** (after AgentsNet fixes + rerun): KG arm must beat text notes at matched
  budgets in the rerun grids. If not, fix retrieval further — no new environments.
- **Gate 2** (ALFWorld): starts only after Gate 1 passes.

## 3. Experiments

| # | Question | Main figure | Must-show condition |
| --- | --- | --- | --- |
| E1 | Same answers for fewer bytes? | success vs total bytes (log axis) | fact store matches best arm's success at far fewer bytes |
| E2 | Does the gap grow with world size? | success & bytes vs number of facts | byte gap grows with world size at flat success (AgentsNet carries this; ALFWorld is fixed-size) |
| E3 | Robust to weak clients? | precision/recall + success vs noise rate | checked store stays near-exact; unchecked degrades |

**Multi-hop analysis is deferred.** No remaining environment has real hop depth —
AgentsNet and ALFWorld are both one-hop — so a multi-hop retrieval claim cannot be
supported here and is cut rather than faked.

## 4. Baseline arms (the reviewer-facing core)

| Arm | Access | Nature | Lineage to cite |
| --- | --- | --- | --- |
| Independent | none | — | floor |
| Centralised RAG | pooled index on the server | static | Lewis 2020 (RAG), Karpukhin 2020 (DPR); server-side RAG such as HippoRAG for the graph variant |
| Shared notes (text) | exchanged writes | temporal | Mem0 (2504.19413), PlugMem (2603.03296) |
| Ours (typed fact store) | federated writes, shared reads | temporal | — |

`text_notes` in the code is the current implementation of the Centralised RAG arm: the
server pools every client's text and each client queries that pool. The graph variant is
a second implementation of the same arm, not a separate row.

**Ablations:** (a) ours minus type checks / corroboration (E3); (b) freeze ablation:
disable updates after round k — if frozen-KG still beats frozen-text at matched bytes,
structure (not freshness) carries the result.

### Fairness rules (hard, baked into harness)

1. One retriever everywhere: **BM25** (deterministic, no server, lexically adequate for
   named entities — node names, dataset names, object names). Embeddings only as a
   follow-up ablation, and only if a feasibility probe shows lexical misses in top-k.
2. One chunker, one char budget per turn for every arm.
3. **Tuning symmetry:** the adapted baseline gets a tuning pass as careful as ours gets;
   say this explicitly in the setup section.

### Literature references to pull details from

- Server-side RAG baseline: HippoRAG or a comparable graph-RAG implementation
- Anti-echo / citation: ContextCite 2409.00729

## 5. Privacy: the weak claim, and what we admit

Trust model paragraph (must appear in the paper):

> The server is trusted and observes contributions at aggregation time. Privacy, as
> considered here, means clients never learn contributor identities, never see other
> clients' raw observations, and do not know which other clients exist. We do not claim
> unlinkability, and adversarial-server attacks are future work.

### What we claim (deliberately weak)

1. **Field minimisation.** A client publishes a typed projection of its observation,
   never the observation. Measured: the Scout's observation carries `score`; the fact
   store publishes only `(A, CONNECTED_TO, B)`, while `text_notes` ships the whole JSON
   including the score.
2. **No contributor identity in the knowledge graph.** Newest-round-wins needs rounds,
   not client ids; contributor names live only in side accounting (bytes per client).
3. **No raw observation sharing.** The store holds facts, not the client's view.

### What we admit

- The server sees every fact and which client asserted it. The trust model is stated,
  not solved.
- With one agent per role, fact *type* identifies the source: a `CONNECTED_TO` fact can
  only be the Scout's. No retrieval mechanism changes that.
- With two clients, a client can infer the other's contribution by subtracting its own.
- No unlinkability, no defence against an adversarial server, and no protection against
  inference from the facts themselves — the shared graph reveals what it is meant to
  reveal, because that is the utility.
- Privacy is never a scored comparison against another arm. The comparable columns are
  success and bytes.
- Known leak, unfixed: `glosses` carries a per-client relation profile
  (`"Tyler (subject of CONNECTED_TO)"`), is broadcast to every client, and nothing reads
  it. Removing it from the broadcast is free.

### Cheap improvement already planned

**Remove contributor identity from KG state.** That upgrades the honest sentence to "the
KG state contains no contributor identity" — a checkable claim rather than an
aspiration.

## 6. Known bugs to fix before any rerun (AgentsNet)

1. Retrieval counts items, not characters — KG starved at equal k (e.g., 0/60 true edges
   at k=24 on ws/30). Budget retrieval in characters, not item count.
2. PPR "Yes-hub": Committer's own answer-values become the highest-PPR anchors —
   useless self-reflection crowds out true edges. Replace PPR with ranked lookup over the
   fact table (also the simplification we wanted); drop embedding alignment (merged zero
   names, moves megabytes).
3. Score leak in text_notes: Scout's score reaches the Committer. Remove.
4. Context window: local ollama (~2,050 tokens default) silently drops older turns and can
   cut the observation out of long single turns. Set num_ctx explicitly server-side,
   log prompt tokens, flag when usage hits the cap. Remote: unknown — confirm.
   *(Done: `num_ctx` is now sent for ollama models and prompt tokens are logged.)*
5. Causal relations return: `REQUIRES`, `CAUSES`, `PREVENTS` and `DOES_NOT_AFFECT` go back
   into the relation set at ids 6-9, unchanged. `CODE_NOTES.md` records the earlier
   removal and has to be updated with it.

## 7. Statistics

- >= 12 tasks x >= 3 seeds per arm; paired by task; bootstrap CIs; stratify results by
  graph family (ws/ba/dt) — single-seed intervals were ±0.35, unusable.
- Report the kill criteria next to each result (§8.1 of REVISED_RESEARCH_PLAN habit).

## 8. Claim reframing note (from the first full run)

The hoped-for ordering KG-LLM > KG-rules > text is not defensible from evidence so far:
the rules extractor is exact (no false edges), so LLM extraction can only match it or add
noise. Defensible claims instead:
- structured facts at equal token budget beat raw text C1;
- LLM extraction approaches rules-extraction quality at higher cost (not above it);
- the hallucination-reduction claim, if kept, is about the *decision* agent (fewer invalid
  actions when fed facts) — not about the extractor.

## 9. Explicitly cut to future work

Usefulness feedback loop, emergent relations, weak-client voting, privacy attacks,
τ²-bench, extra consensus rules, AWS MACS, Collab-Overcooked, OpenRCA (gated data,
released set mismatch, single-agent), FKGQA (no remaining multi-hop environment).

## 10. Immediate next actions (in order)

1. Fix the bugs in §6 — one per commit session, verify each.
2. Build the server-side RAG baseline (§4) and the fairness harness around it.
3. AgentsNet rerun (Gate 1), 16r x 1e grid, 3 seeds.
4. ALFWorld Scout/Executor harness (Gate 2).
