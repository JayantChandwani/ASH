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
- **Scores:** each node's mass is divided by its number of neighbours; a link fact scores
  the mean of its ends, a value fact its subject; newest facts as the fallback.

The relation's properties decide *which* nodes are in the walk, but never *how much*
an edge carries. That is what this plan changes.

## Part 1: fact scores shared out by relation functionality (done, 2026-11-30)

### What was tried first, and why it does nothing

The first version weighted the **walk's edges** by functionality. `pagerank()` divides each
node's outgoing weights by their sum, so weights only matter between edges of
**different** relations at the same node. Every edge of one relation leaving a node gets
the same weight, so inside one relation (all of ALFWorld's locations) the walk was
byte-identical to the unweighted one. The claimed effect on busy receptacles did not
exist. It was also mostly unnecessary: with `degree_norm` on (the default), a busy
receptacle already does not flood.

### The real weakness, and the fix

A link fact scored the **average** of its two ends; a value fact scored its subject. So
`(mug 1, inReceptacle, desk 1)`, the single most useful fact about the mug, was dragged
down by the busy desk's low weight and ranked **below** `(mug 1, isClean, True)`.

Now each entity's weight is **shared out over its facts, relation by relation**:

> score(fact) = weight(subject) × forward(r) + weight(object) × backward(r)
> (a value fact has only the first part)

`forward(r)` is the number of distinct subjects of `r` divided by its number of facts;
`backward(r)` the same for objects. The declared properties fix part of it:
single-valued and shared-slot relations have `forward = 1`; symmetric relations use one
number both ways (distinct endpoints divided by twice the number of facts).

- An entity's **state** (its location, its answer, `opened`) gets its full weight:
  "slot first" follows from the properties, with no extra rule.
- Many-valued relations share: four `WANTS` facts each get a quarter.
- A busy receptacle gives each of its many objects only a small share (`backward = 1/9`).
- Symmetric relations weigh less the more crowded they are.
- Everything is counted from the store at each retrieval: no tuned constant.

### Code (`typed_ppr.py`, `server.py`, `sharing.py`, `config.yaml`)

- `TypedPPRRetriever(..., scores="mean" | "functionality", degree_norm=True)`;
  `AlignmentConfig.fact_scores` (default `mean`) and `degree_norm` (default `true`).
- `_functionality(entities)` returns `(forward, backward)` per relation, counted over
  every fact whose subject is an entity (value relations too); `_score` combines the ends.
- The walk itself is unweighted, as before.

### Self-tests (in `typed_ppr.demo()`, passing)

- Shares: `inReceptacle` forward 1 and backward 0.2 with five objects on a desk; four
  `WANTS` share 0.25; a ring of four nodes gives `CONNECTED_TO` (0.5, 0.5).
- With `functionality`, the mug's location ranks above `isClean`, with `degree_norm` on and
  off, and at most one of the desk's other objects reaches the top 6.
- With `mean`, the location ranks below `isClean`; with `mean` and `degree_norm` off, two of
  the desk's objects flood the top 6.
- AgentsNet: with no answers about the asked nodes, their neighbour edges still lead.
- Every earlier typed PPR test still passes.

Which combination becomes the default (`mean` or `functionality`, `degree_norm` on or off)
is decided by Part 2.

## Part 2: an offline retrieval check, for development (built; revised 2026-11-30)

`experiments/retrieval_check.py`. Uses the recorded consistency episodes
(`data/consistency/`), so it needs no LLM and runs in minutes.

- Replay each episode's uploads into `OursMemory` (`experiments/memory/ours.py`), round by
  round. At each recorded step, build the store the stepping agent would search (the
  facts some *other* agent supports, as `GlobalAlignmentSharing.sync` does) and take its
  terms from the recorded observation (`observation["terms"]`).
- **Needed facts (ALFWorld):** the reachable true state (see
  `experiments/consistency_test.py`) of the objects and receptacles **named in the
  episode's task line**: each one's location slot, and `opened` for receptacles,
  **excluding facts already stated in the current observation**. Retrieval's job is to
  bring in what the agent cannot see; the first version (facts about the entities named
  on screen) mostly asked for what was already on screen, and could not separate the
  variants (all within one fact of each other over 185 needed facts).
- **Measures per retriever:** recall of needed facts at k = 1, 2, 4 and 8, and mean
  reciprocal rank (how high the first needed fact appears), because the scoring changes
  the order more than the set, and the live context budgets keep far fewer than 8 facts.
  Precision against the current truth and characters retrieved stay as side notes:
  precision is about 0.985 for every retriever, since our store resolves conflicts.
- **Episodes:** all 20 ALFWorld tuning games (`--episodes 0`).
- **AgentsNet:** a plumbing check only. Its one walkable relation (`CONNECTED_TO`) means the
  typed variants should rank the same there.
- **Retrievers:** lookup; untyped PPR; typed PPR with `fact_scores` `mean` and
  `functionality`, each with `degree_norm` on and off; BM25 and dense (Part 4) when built.
- **Limit, stated in its output:** scripted agents write no goal, so goal words are not
  tested offline.
- Development only, on tuning episodes only. The RQ2 result is the live pilot.

**Decision rule, fixed before the revised check runs:** if `mean` and `functionality`
differ by less than 0.02 in mean reciprocal rank on the task-focused measure, the Part 6
pilot runs **both** typed variants, and the write-up says the weighting was chosen live,
not offline. Otherwise the better one (and its `degree_norm` setting) goes to the pilot.
If neither the check nor the pilot shows a difference, the simpler `mean` stays.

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
typed_ppr_functionality:
  sharing.mode: global_alignment
  extractor.mode: llm
  alignment.retriever: typed_ppr
  alignment.fact_scores: functionality
```

`experiments/comparison_grid.py` looks a name up there first and falls back to today's
grammar, so old arm names still work. The protocol lock already refuses a changed setting.

## Part 6: live pilot (the RQ2 gate)

ALFWorld tuning games (`valid_seen` 0-19), our store with the LLM extractor, arms: typed
PPR (the weighting chosen in Part 2, or both variants under its decision rule), lookup,
BM25, dense, untyped PPR. Success runs plus
probe runs (`probe_every=3`, `probe_retrieval=decision`). Primary measure: correct rate on
seen questions; `answer_in_context` as the diagnostic. Gate (`docs/PAPER_PLAN.md`): if no
retriever gives clearly more correct beliefs than lookup, RQ2 reports that lookup is
enough.

## Order

1. Part 2 (Part 1 is done), to choose the scoring and `degree_norm`.
2. Parts 3, 4 and 5, independent of each other.
3. Part 6.

## Out of scope

- Matching query words to relation names (considered and dropped).
- Tuning anything on evaluation tasks.
- Changing seeds or the value-seed weight.
- Weighting the walk's edges (tried; no effect inside one relation, see Part 1).
