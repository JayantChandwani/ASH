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
| 1 | AgentsNet vertex cover (+ matching) | controlled setting | built; needs 4 bug fixes |
| 2 | FKGQA (arXiv 2603.06582) | realistic, sharing forced by construction | verify numbers + split first |
| 3 | ALFWorld | embodied, cheap; invented Scout/Executor split | parked until gate 2 |
| — | τ²-bench (telecom, per-subsystem agents) | follow-up paper extension | future work |

Rationale: each covers a different action-space family (graph games, sharded KG QA,
embodied household, dialogue+tools). τ²-bench needs a strong LLM user simulator and
pass^k-sized repeats; wrong cost/benefit for this paper.

Scout/Executor split in ALFWorld mirrors AgentsNet roles — same role-partition
methodology, stated openly in the paper.

### Decision gates

- **Gate 1** (after AgentsNet fixes + rerun): KG arm must beat text notes at matched
  budgets in the rerun grids. If not, fix retrieval further — no new environments.
- **Gate 2** (FKGQA verification): numbers, split mechanics, and baseline arms verified
  from the paper + code before any harness work starts.
- **Gate 3** (ALFWorld): starts only after Gate 2 passes.

## 3. Experiments

| # | Question | Main figure | Must-show condition |
| --- | --- | --- | --- |
| E1 | Same answers for fewer bytes? | success vs total bytes (log axis) | fact store matches best arm's success at far fewer bytes |
| E2 | Does the gap grow with world size? | success & bytes vs number of facts | byte gap grows with world size at flat success (AgentsNet + FKGQA carry this; τ²/ALFWorld fixed-size) |
| E3 | Robust to weak clients? | precision/recall + success vs noise rate | checked store stays near-exact; unchecked degrades |

**Multi-hop analysis (inside E1/E2):** label FKGQA questions by required hop depth
(1-hop vs 2-hop); report success vs hop depth. Our multi-hop fact-following retrieval
should separate from single-shot arms only at depth >= 2. Crucially the text baseline must
be iterative (same number of retrieval rounds as our hop expansion, same char budget per
round) — otherwise the gain is "iteration", not structure. Multi-hop expansion must live
inside the char budget.

## 4. Baseline arms (the reviewer-facing core)

| Arm | Access | Nature | Lineage to cite |
| --- | --- | --- | --- |
| Independent | none | — | floor |
| Centralised RAG | pooled index | static | Lewis 2020 (RAG), Karpukhin 2020 (DPR) — BM25 is their own baseline |
| Centralised iterative RAG | pooled, multi-round | agentic | IRCoT (Trivedi 2022), FLARE (Jiang 2023) |
| Federated RAG (adapted DRAG) | per-shard, P2P serverless | static | DRAG (arXiv 2505.00443) |
| Federated iterative RAG | per-shard, multi-round | agentic | same lineage |
| Shared notes (text) | exchanged writes | temporal | Mem0 (2504.19413), PlugMem (2603.03296) |
| Ours (typed fact store) | federated writes, shared reads | temporal | — |

**Ablations:** (a) ours minus type checks / corroboration (E3); (b) freeze ablation:
disable updates after round k — if frozen-KG still beats frozen-text at matched bytes,
structure (not freshness) carries the result.

### Fairness rules (hard, baked into harness)

1. One retriever everywhere: **BM25** (deterministic, no server, lexically adequate for
   named entities — node names, dataset names, object names). Embeddings only as a
   follow-up ablation, and only if a feasibility probe shows lexical misses in top-k.
2. One chunker, one char budget per turn for every arm.
3. **Same number of retrieval rounds** for the multi-hop comparison.
4. **Tuning symmetry:** the adapted baseline gets a tuning pass as careful as ours gets;
   say this explicitly in the setup section.

### Literature references to pull details from

- DRAG: https://github.com/xuchenhao001/DRAG (check code, deps, licence before adapting)
- FeB4RAG benchmark: arXiv 2402.11891 (SIGIR 2024) — protocol vocabulary for related work
- Federated RAG systematic mapping: arXiv 2505.18906 — related-work backbone; source of
  fallback candidates if DRAG adaptation proves hard
- Efficient Federated Search for RAG: ACM 3721146.3721942
- Multi-hop/iterative: IRCoT, FLARE; anti-echo / citation: ContextCite 2409.00729

## 5. Privacy position (stated boundary, not a scored claim)

Trust model paragraph (must appear in the paper):

> The server is trusted and observes contributions at aggregation time. Privacy, as
> considered here, means clients never learn contributor identities, never see other
> clients' raw observations, and do not know which other clients exist. We do not claim
> unlinkability, and adversarial-server attacks are future work.

- DRAG is the *serverless extreme* (no all-seeing party; peer ownership topology is
  exposed by design). Ours is the *server-assisted extreme*. Different secrets protected —
  not better/worse on one axis. **Never table privacy as a scored comparison vs DRAG.**
  The comparable columns are success and bytes.
- Cheap real improvement (planned task): **remove contributor identity from KG state.**
  Newest-round-wins only needs rounds, not client ids; contributor names live only in
  side accounting logs (bytes per client), not in the knowledge graph. Upgrades the
  honest sentence to: "the KG state contains no contributor identity."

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
released set mismatch, single-agent).

## 10. Immediate next actions (in order)

1. Commit this doc.
2. Fix the four bugs (§6) — one per commit session, verify each.
3. AgentsNet rerun (Gate 1), 16r x 1e grid, 3 seeds.
4. FKGQA verification (Gate 2): numbers, split mechanics, asker-routing design — settle
   what "bytes" means for the federated-RAG arm before harness work.
5. Fetch and read DRAG code; decide adaptability (deps, licence, BM25-core compatibility).
6. ALFWorld Scout/Executor harness (Gate 3).
