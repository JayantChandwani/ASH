# Retrieval (RQ2): implementation plan

Hand-off plan, written 2026-11-30. Base commit: `61d4ec2`. Read `README.md` (setup),
`docs/CODE_NOTES.md` (code layout, the typed PPR section) and `docs/EXPERIMENT_PLAN.md`
(RQ2) first. Work in your own git worktree. Do not commit; the work is reviewed first.

## The question

Over the same shared store, does typed retrieval lead agents to more correct beliefs than
lexical, dense and untyped graph retrieval? Judged live, by belief probes answered only
from what the agent read that turn.

## What typed retrieval does today (`ash/global_alignment/typed_ppr.py`)

- **Entities vs values** come from schema properties: a node is an entity if it is a
  subject, or the object of a relation that is `symmetric`, has a `shared_slot` or is
  `object_entity`.
- **Seeds:** entity names (weight 1 per matching word), and values' words seeding their
  subject (`VALUE_SEED = 0.5`). The terms are the screen words plus the agent's own goal.
- **The walk:** personalised PageRank over entity-to-entity facts, **every edge weight
  1.0 in both directions** (`_graph`).
- **Scores:** a link fact scores the mean of its ends' walk mass, a value fact its
  subject's; newest facts as the fallback. (Until 2026-11-30 each node's mass was also
  divided by its number of neighbours; see Parts 1 and 2.)

The relation's properties decide *which* nodes are in the walk, but never *how much*
an edge carries. That is what this plan changes.

## Parts 1 and 2: decided, typed PPR stays minimal (done, 2026-11-30)

**Decision:** typed PPR keeps only what the schema justifies, with no correction for busy
nodes:

- entities and values decided by the schema's properties;
- seeds from entity names and, at half weight, from values' words (screen words plus the
  agent's goal);
- a plain personalised PageRank walk over entity-to-entity facts;
- a link fact scores the mean of its two ends, a value fact its subject;
- newest facts when nothing matches.

**How it was decided:** `experiments/retrieval_check.py` replays the 20 ALFWorld tuning
games (high change) with no model. At each step it asks for the task's entities' state
that is not already on screen, and scores the ranking:

| Retriever | MRR | r@1 | r@2 | r@4 | r@8 |
| --- | --- | --- | --- | --- | --- |
| **typed PPR, minimal** | **0.590** | **0.282** | **0.423** | 0.542 | 0.641 |
| typed PPR + functionality shares | 0.564 | 0.275 | 0.410 | 0.551 | 0.644 |
| untyped PPR | 0.548 | 0.262 | 0.403 | 0.508 | 0.625 |
| typed PPR + functionality + divide by neighbours | 0.526 | 0.258 | 0.375 | 0.515 | 0.641 |
| lookup | 0.525 | 0.260 | 0.362 | 0.508 | 0.643 |
| typed PPR + divide by neighbours (the old default) | 0.503 | 0.237 | 0.355 | 0.480 | 0.635 |

Both corrections shrink busy nodes, and in ALFWorld the busy nodes are often what the task
names (`fridge`, `coffeemachine`). Weighting the walk's edges by functionality was tried
first and has no effect inside one relation. These are reported as tried and dropped.

**The cost, stated in `typed_ppr.demo()`:** weight gathers at a busy node next to a seed,
so its links can fill spare places (the AgentsNet case that motivated dividing by
neighbours comes back mildly). The live RQ2 runs on AgentsNet will show whether it
matters.

**Limits of the check:** development only, tuning games only; scripted agents write no
goal, so goal words are untested offline; AgentsNet is a plumbing check only. Precision
(0.998 everywhere) separates nothing. No bootstrap intervals were computed; the gaps are
small (0.065 MRR between typed PPR and lookup).

## Part 3: probes in `decision` mode (about half a day)

Today a probe triggers a second retrieval keyed on the question's own names
(`runner.py`, `run_protocol`, around line 134). That measures whether the store *can* be
searched, not whether the agent's own retrieval gave it what it needed.

- `ExperimentConfig.probe_retrieval: question | decision` (default `question`), passed to
  `run_protocol` from `main.run_one`.
- `decision`: no second retrieval; the agent answers from the observation, its history and
  the `knowledge` it was given for this decision. Record that knowledge as the probe's
  `retrieved`.
- **`answer_in_context`:** each probeable env gets `evidence(question, text) -> bool`.
  ALFWorld: a line names the object and its true location. AgentsNet: a `CONNECTED_TO`
  line names both nodes. `probes.record` stores it; `probes.tally` adds
  `probe_answer_in_context`.
- Self-tests in `runner.py` and each env: `decision` mode never calls `recall` with the
  question's terms; `answer_in_context` is true exactly when the answering line is there.

## Part 4: lexical and dense retrieval over our store (about 1 day)

- `RetrieverKind` gains `bm25` and `dense`.
- **BM25:** each fact as a text line (`str(Triple)`); reuse the scoring in
  `ash/text_notes/bm25.py` by moving it into a function over texts, used by both, with no
  change to `BM25Retriever`'s behaviour.
- **Dense:** embed each fact line once with `cfg.embedder` (cache by line), embed the
  terms per call, rank by cosine. New file `ash/global_alignment/dense.py`.
- Both: newest-facts fallback, k = 8, no echo (they search the same per-role store).
- Self-tests: each finds an obvious fact, falls back to newest facts with no terms, and
  never returns the agent's own facts.

## Part 5: arm presets (about half a day)

`experiments/arms.yaml` maps an arm name to config overrides, for example:

```yaml
ours_typed_ppr:
  sharing.mode: global_alignment
  extractor.mode: llm
  alignment.retriever: typed_ppr
```

`experiments/comparison_grid.py` looks a name up there first and falls back to today's
grammar, so old arm names still work. The protocol lock already refuses a changed setting.

## Part 6: live pilot (the RQ2 gate)

ALFWorld tuning games (`valid_seen` 0-19), our store with the LLM extractor, arms: typed
PPR (minimal, as decided above), lookup, BM25, dense, untyped PPR. Success runs plus
probe runs (`probe_every=3`, `probe_retrieval=decision`). Primary measure: correct rate on
seen questions; `answer_in_context` as the diagnostic. Gate (`docs/PAPER_PLAN.md`): if no
retriever gives clearly more correct beliefs than lookup, RQ2 reports that lookup is
enough.

## Order

1. Parts 1 and 2 are done.
2. Parts 3, 4 and 5, independent of each other.
3. Part 6.

## Out of scope

- Matching query words to relation names (considered and dropped).
- Tuning anything on evaluation tasks.
- Changing seeds or the value-seed weight.
- Corrections for busy nodes: dividing by neighbours, functionality shares, and weighting
  the walk's edges (all tried and dropped, see Parts 1 and 2).
