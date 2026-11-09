# Code notes — the "why" behind `ash/`

Rationale that used to live in module docstrings. Only non-obvious
decisions, invariants and traps are recorded; anything the code already
says clearly is not repeated. Kept separate from the code so a reader can
follow the implementation without prose in the way.

## `global_alignment/relations.py`

- Closed tuple. Its **order is the protocol**: it is the uplink encoding
  and the key of each relation matrix, so new relations must be appended.
- Local predicates map onto these by **exact name match**; mismatches are
  dropped silently (see `client.send`).
- **Six relations, all environmental.** The four causal ones (`REQUIRES`,
  `CAUSES`, `PREVENTS`, `DOES_NOT_AFFECT`) and the `kind` field were removed
  (2026-10): an agent cannot check a causal claim against anything it
  observes, so such a fact can be neither filtered nor rated. They sat last
  in the tuple, so ids 0-5 did not move and old logs stay comparable.
- `temporal` — the object can change during a run, so the newest observation
  replaces the old one. This is the only property the **rules** extractor
  reads.
- `single_valued` — a subject has at most one object at a time.
- `symmetric` — `(a, r, b)` also means `(b, r, a)`.
- `description` — the one-line meaning extractors must follow, so two agents
  never state the same fact with different relations.
- **`single_valued` and `symmetric` are both enforced.** `AlignmentServer.key()`
  canonicalises a symmetric fact to `(min, r, max)`, so both directions are one
  fact, and `relation_matrices()` fills both cells. `assert_fact` applies
  newest-round-wins to every single-valued relation. `CONNECTED_TO` is the only
  symmetric relation; `LOCATED_AT`, `HAS_STATE`, `PART_OF` are single-valued.

## `global_alignment/concepts.py`

Slot record: `prototype` (running-mean embedding = the address), `mass`,
`label` + `label_emb` + `gloss` (frozen at mint), `aliases` (a free synonym
dictionary, word → count), `source` (minting client).

- **mint** when the nearest prototype is farther than `tau` (cosine), or when
  there are no slots yet. Label, gloss and source are set once.
- **attach** to the nearest prototype within `tau`. The prototype folds in
  count-weighted — `(mass·p + w·e) / (mass + w)` — so young slots swing fast
  and mature slots barely move. Attachers never rename.
- **relabel** when the prototype drifts farther than `tau` from `label_emb`:
  the most frequent alias takes over. Frequency is the vote.
- **Invariant: slot ids are append-only and never renumbered.** Everything
  downstream is indexed by id.
- The attach threshold is `attach_distance` (formerly `tau`). `detach` was
  removed along with the veto — see the server section.

## `global_alignment/server.py`

`AlignmentConfig` lives here, following the `SimulationConfig`-in-`simulation.py`
convention of keeping a config with the module it configures. It holds the
package's hyperparameters — `attach_distance`, `ppr_damping`,
`ppr_iterations` — all Hydra-configurable from `ash/configs/config.yaml`
under `alignment:`.

State: one `ConceptStore`, `_known_words` (`(source, word) → slot`), and the
**fact table**:

- `facts`: `(s, r, o)` slot ids → `support`, a dict of source → the round the
  server last applied that source's claim. A fact exists only while `support`
  is non-empty.
- `slots`: `(s, r)` → the competing values, for single-valued relations only.
- Symmetric relations are keyed `(min(s, o), r, max(s, o))`, so both
  directions are one fact (`key()`).

Clients upload changes, not their store: `asserted` and `retracted`, neither
carrying a round. **The server stamps the round** — `self.round`, one per
`aggregate` call — instead of trusting the client, because otherwise a buggy
or weak client could claim a later round and overrule everyone. One
consequence: a conflict inside a single sync is always a dispute, since both
claims get the same stamp. `aggregate`:

1. ground new words — reuse `_known_words`, else `attach_or_mint`;
2. apply **every** payload's retractions before any assertion, so a source
   that is changing its mind is not counted as overruled;
3. apply assertions;
4. update dispute tracking; `round_stats` reports open disputes, disputes
   resolved this round with their lifetimes (in aggregate calls), and the
   running `overruled` count.

**`retract(source, key)`** removes only that source's entry from `support`;
the fact is deleted when no supporter is left. Retracting a fact that is
already gone is a no-op (newest-first may have deleted it first).

**`assert_fact(source, key)`**, for single-valued relations, using the
server's current round:

1. the source's support leaves its other values in the slot (one value per
   source per slot);
2. any competing value whose newest support is from an **older round** is
   deleted, whoever supports it (counted in `overruled`);
3. a competing value from the **same round** stays: the slot is disputed.

Newest-first applies to every single-valued relation, temporal or not: the
extractor never retracts non-temporal facts, so without it a non-temporal
dispute could never end. The cost is that a wrong late claim beats a correct
early one. Multi-valued relations are only ever removed by retraction.

A dispute ends when a newer round's value arrives or a retraction leaves one
value. Agents see it through `GlobalAlignmentSharing.recall` as one line,
`(A, HAS_STATE, No | Yes) disputed`.

**Known gap.** A source whose value was overruled still holds it locally and
never re-sends it (it only sends changes). If the newer value is later
retracted, the slot goes empty even though that source still believes the
old value. `overruled` counts how often the gap can open.

A client created with a filled store treats its contents as asserted; use
`client.record(added, removed)` for later changes.

**Removed (2026-10): the relation scorer.** An MLP that predicted the
relation between two concept prototypes, trained on each round's new
triples. Nothing read its output after the relational veto went, it could
only guess relations from name embeddings (meaningless for node names), and
its weights could not forget deleted facts. Recover it from git history
(commit `40d3cdb`) if a use appears.

- `relation_matrices()` is rebuilt from current facts on every broadcast:
  `G[r][s, o] = 1` for each fact, and also `G[r][o, s]` for symmetric
  relations. Deleted facts leave no trace. Nothing reads the matrices at the
  moment; clients only store them.
- `belief()` was removed with the old evidence log; the fact table replaces it.

### Removed: the relational veto

Deleted 2026-10. Recorded here because it was a real mechanism and may return.

**What it did.** A fresh mint was re-examined against the *pre-round* relation
matrices, so a contribution could never justify its own placement. Support for
a candidate slot accumulated as `G[r][x, o]` when the newcomer appeared as
subject of a triple whose object was grounded, and as `G[r][s, x]` when it
appeared as object. If the best candidate was not the slot already assigned,
cleared `kappa` (0.3), and sat within `tau_wide` semantically, the word was
detached from the new slot and attached to the winner. The slogan was
"relations propose, distance disposes". It armed only once
`sum(relation_counts) >= min_evidence`, so round-0 structure was not treated
as signal.

**Why removed.** It over-merged. With the veto on, `trombone` — 0.497 from its
nearest prototype, comfortably outside `attach_distance`, so it should mint —
was folded into the *drone* slot anyway; with the veto off it correctly minted
its own slot. And it could not be tuned out, because the two cases it had to
separate were too close: the rescue case (`accumulator`) sat at 0.583 from its
target while `trombone` sat at ~0.50. Any `tau_wide` loose enough to rescue
`accumulator` also swallowed `trombone` — no value did both. It was also
invisible in the 2-round experiment, since it only armed once `min_evidence`
triples existed. Separately, it read the matrices one direction at a time, so a
symmetric relation's split evidence under-counted its support.

**What was removed, and what to restore.**

- `AlignmentServer._veto_target` — the candidate scoring described above
- pass 2 of `aggregate` — the `pre_G` snapshot, `veto_on`, and `minted` tracking
- the trailing zero-mass ghost reclaim loop
- `ConceptStore.detach` — its only caller was the veto; ghosts existed solely so
  ids would not shift when a mint was undone
- the `tau_wide`, `kappa` and `min_evidence` parameters

To bring it back: restore `detach` and the ghost invariant, re-add the three
parameters to `AlignmentConfig`, and reinstate pass 2. A better-built
replacement would be an explicit merge pass over near-duplicate slots rather
than a per-word override — overriding the distance rule one word at a time is
what made its threshold impossible to set.

## `global_alignment/client.py`

Uplink payload is `{source, entities: [(name, emb, gloss)], asserted:
[(s, rel_index, o, round)], retracted: [(s, rel_index, o)]}`, holding only
what changed since the last `send`: words not sent before, and the net
assertions and retractions queued by `record(added, removed, round)`. A fact
added and removed between two sends cancels out and is not sent. `record`
also applies the change to the local store. Triples whose predicate is not
in `RELATIONS` are **dropped silently**; it is not an error.

`gloss` is a template built from the agent's own triple roles; it is not an
LLM call. `fit()` returns an empty list and exists only to satisfy
`FLClient` — there are no trainable weights on this side. `receive` deep
copies the frame so later training can never mutate the local copy.

## `global_alignment/ppr.py`

The graph is populated explicitly: `add_triples` makes undirected edges
weighted by co-occurrence count, `refresh_synonyms` adds graded same-as
links. `retrieve` calls `_sync` first, so callers never refresh by hand, and
detection is by count comparison because stores are append-only.

Seeds are entities matching the query tokens, weighted by overlap fraction.
The walk is power iteration with dangling mass redirected to the
personalization vector. A fact scores as the **mean mass at its two
endpoints**, normalised by the top score, and that score is packed into the
triple's `confidence` field.

- **`synonym_fn` is never wired anywhere**, so `syns` is always empty and
  every retrieval runs on fact edges alone.
- **Trap:** `_merged` lets a synonym weight overwrite a fact weight on the
  same edge. Fact weights are integer occurrence counts and synonym weights
  are cosine similarities in [0, 1], so enabling synonyms would silently
  downgrade fact edges.

## `kg.py`

Three things in one module: the generic store, the triple store, and the
per-round log.

`KnowledgeStore` is what every sharing arm stores knowledge in. It owns the
list of items, `add`, `items` and `len`; a subclass only says how raw input
becomes an item (`coerce`) and how to render itself as plain data
(`snapshot`). `KGStore` holds triples; `text_notes.NoteStore` holds free-text
notes, raw observations included. Neither carries retrieval logic, so the
retrievers (`ppr.PPRRetriever`, `text_notes.BM25Retriever`) stay swappable.

`KGStore.snapshot()` renders exact state as `{nodes, edges}`. `Triple` is
just `(subject, predicate, object)` — it carries no score. Retrieval order is
the only relevance signal, and it lives in the retriever, not on the fact.
`NoteStore.snapshot()` gives one node per note and no edges, so the viewer
draws notes too.

`KGLog` writes one JSON line per round:
`{"round": n, "time": ..., "graphs": {"global": {...}, "A": {...}}}`. Any
object with `snapshot()` can be logged (every store, `AlignmentServer`,
`NotesServer`). Written only when `log_kg` is on, deliberately separate from
the normal log so large graphs never reach the console.
`frontend/kg_viewer.html` draws the file.

## `sharing.py` and `config.py`

`sharing.mode` in the config picks how agents share; the mode names match
the packages that implement them:

| mode | class | stores | retrieves with |
| --- | --- | --- | --- |
| `none` | `sharing.NoSharing` | nothing | nothing (the independent arm) |
| `global_alignment` | `global_alignment.sharing.GlobalAlignmentSharing` | triples from the extractor, aligned on the server | PPR |
| `text_notes` | `text_notes.sharing.TextNotesSharing` | each agent's raw observation as a note | BM25 |

Every mode has the same four methods, so the runner never knows which one
it has: `record` (after each action), `sync` (end of round: upload,
aggregate, broadcast; returns per-round stats), `recall` (text for the
prompt), `stores` (what `KGLog` writes).

**`text_notes` is currently the raw-sharing arm.** It stores raw
observations, because who writes free-text notes (fixed rules or the
agent) is not decided. Agent-written notes become a second note source in
the same package once it is.

**Enum members are lowercase on purpose.** OmegaConf matches enum config
values by member *name*, so `mode: global_alignment` in YAML only validates
if the member is named `global_alignment`.

`config.Config` is the whole run's config; `main.py` registers it with
Hydra, runs `agentsnet.runner.run_from_config`, and writes `results.json`
(config plus per-round history) into the Hydra output directory. Every
setting can be overridden on the command line, for example
`python -m ash.main sharing.mode=text_notes simulation.global_rounds=3`.
Rounds and local epochs come from `simulation`, not from `env`.

## `extractor.py`

`observe(agent, round, observation, action)` runs after every action, on the
observation taken **after** the action, and returns a `Delta` of facts added
and removed. The runner also records each agent's starting observation, so
every unit's `state` is the view before its action. `units` (state, action,
observation) stay on the client; only triples ever leave.

Two modes, chosen by `extractor.mode` in the config:

- **`llm`** (default): one LLM call per step sees the agent's role prompt
  (`contexts`), its last `window` units and its own current facts, and
  returns `asserted` and `retracted` lists. The reply schema offers **every
  global relation** (six, all environmental), so it writes only facts the
  agent can observe. Retractions are accepted only for facts the agent holds,
  so it can retract non-temporal facts too. It never sees retrieved knowledge,
  so it cannot re-upload other agents' facts as its own.
- **`rules`**: the dataset's reader turns the observation into facts and the
  diff against last time gives the change. A fact is retracted **only if its
  relation is `temporal`**: a neighbour not seen this time has not stopped
  being a neighbour. So `read` must report everything the agent currently
  sees, every time. Exact and free; kept for debugging and as an upper bound
  on extraction quality.

Both modes share `_apply`: a new single-valued fact replaces the agent's own
old value, a fact both retracted and asserted in one step cancels out, and
symmetric facts are keyed once (`fact_key`). `_valid` counts rejects in
`dropped`.

No outcome or score is passed in: an agent's extractor sees only what that
agent sees, so the Committer's facts can never carry the score.

The old `learn()` (causal relations only, never wired) and `end_episode`
were folded into `llm` mode and removed.

**Object strings must be bare, distinct symbols.** Alignment grounds by
cosine distance, so any two objects that differ by one token collapse. This
was measured on `nomic-embed-text`:

| object pair | distance | at `attach_distance=0.25` |
| --- | --- | --- |
| `Yes` / `No` | 0.332 | separate |
| `answer=Yes` / `answer=No` | 0.148 | **merges** |
| `coordinator` / `non_coordinator` | 0.191 | **merges** |
| `in_cover` / `out_cover` | 0.083 | **merges** |

So `attribute=value` objects are unusable — the two values ground to the
same slot and the distinction is lost. Emit the bare value and let the
predicate carry the attribute. `agentsnet/extractor.py` does this: it writes
`(node, HAS_STATE, "Yes")`, not `"answer=Yes"`. The same trap applies to any
closed value set (`Yes`/`No`, `0`/`1`, group names) — the values must be
distinct as strings, and distinct enough for the encoder.

## `agent.py`

The decision call keeps its own chat thread and replays the last
`agent.history_turns` turns (user turn plus its reply) before each new one,
the way ReAct, CLIN ("the trial so far") and AgentsNet's per-node threads
do. The next observation shows what the last action did, so the agent sees
its own past without any extra bookkeeping. `history_turns: 0` gives the old
stateless agent.

Why: a stateless Scout only ever saw its latest inspection and re-inspected
nodes it had already seen. With 4 rounds x 2 epochs on two 8-node graphs it
repeated 6.0 of 8 inspections (`none`) and 3.8 of 8 (`global_alignment`);
with `history_turns: 10`, none.

The thread holds retrieved knowledge too, so a long window repeats old
facts; the window bounds prompt growth. Repeats older than the window can
return; `repeated_inspections` in the experiment shows whether they do.

## `fl/`

- `FLClient.receive` / `fit` / `send` fix only the **directions** of
  communication. Only `send` leaves the client.
- `FLServer.aggregate` / `broadcast` are the mirror image. Payload schemas
  and round order belong to the method and the dataset.
- `run_simulation` loops `global_rounds`, seeds the stdlib RNG and collects
  per-round results. It is deliberately torch-free and payload-agnostic: the
  dataset owns the round and passes it in as `round_fn`.
- `fl/client.py` and `fl/server.py` used to carry a lazy `__getattr__` that
  resolved `FedClient` / `FedServer` from the old `ash.fede` paths. Both the
  shim and `ash/fede` are gone.

## `llm_providers/`

One class serves both backends; the backend is chosen by the **`model`
string prefix**, so switching is a config value and not a code change:

- `ollama/<tag>` — a local ollama daemon;
- `openai/<id>` + `api_base` — a vLLM OpenAI-compatible server. vLLM ignores
  the key but LiteLLM's OpenAI route requires one, hence the dummy default.

`schema` is a JSON Schema dict that constrains the reply to valid JSON on
both backends (vLLM guided decoding, ollama's format flag). Only
schema-conforming tokens can be emitted, so an enum field can never come
back with another keyword. `schema=None` means free text.

## `logger.py`

Debug mode has two inputs and the **operator override wins**:
`ASH_DEBUG=1` forces it on, `ASH_DEBUG=0` forces it off, otherwise the
`debug` argument decides. Noisy third-party loggers (litellm, httpx, …) are
pinned at `WARNING` either way, so debug mode is for our code, not theirs.

## `agentsnet/env.py`

`GraphTaskEnv` is the shared base for AgentsNet tasks. It loads the graph,
reads the node names off it, owns the round/epoch budget and the answer
table, and implements everything the runner calls — `observe`,
`action_schema`, `act`. A task subclasses it and fills three required hooks:
`prompts_for()`, `values()` (the syntactic answer alphabet) and `score()`,
plus an optional `breakdown()` of analysis-only metrics that defaults to
empty. Two tasks exist, `vertex_cover` and `matching`; the other four were
deleted.

The environment **only simulates the world**: no LLM, and no way for agents
to talk to each other. Everything agents learn from one another goes through
the federated knowledge graph.

- Node ids must be exactly `0..n-1`, because answers are indexed by node id.
  Names come from the dataset and are never assigned by us.
- **Two roles for the whole graph, not one per node.** The Scout inspects one
  node and learns its neighbours; the Committer sets one node's answer. They
  are blind to each other's field: the Scout never sees an answer, the
  Committer never sees an edge.
- **Only the Scout is told the score**, so the Committer cannot hill-climb on
  it.
- The Scout's observation carries only its **last** inspection, so it has no
  memory of what it has already looked at. Publishing to the graph is how it
  remembers.
- The Committer sees every answer so far and may revise any of them.
- Each action costs one budget unit; an action over budget, of the wrong
  shape, or naming an unknown node is rejected and counted.

`testing.check_task_env` asserts the shared shape any task must keep: roles
and prompts agree, nothing is rejected, the score is in `[0, 1]`, and every
observation is JSON-serialisable.

## `agentsnet/tasks/vertex_cover.py`

- `coverage < 1.0 → return coverage` is a **deliberate reproduction of an
  upstream bug**, not a mistake. Upstream tests each coordinator by removing
  it and asking whether coverage returns to 1.0; when coverage is already
  below 1 that test passes for everybody, the minimality ratio becomes 1, and
  the penalty vanishes. Keeping the quirk keeps scores comparable to
  published numbers.
- A missing answer counts as not-Yes. All-No returns `0.0`, where upstream
  would divide by zero.
- Only the strategic/coverage half is upstream-faithful; the `get_score` here
  is otherwise the same code path.
- `cover_breakdown` reports coverage, coordinators, non-essential
  coordinators and how many nodes were answered. It is for analysis only and
  never feeds the score, so it does not touch the parity check.

## `agentsnet/tasks/matching.py`

Pair agents up. `get_score` is a **verbatim port of upstream**: a node loses a
point for naming a node that is not a neighbour, for naming a neighbour that
does not name it back, or for abstaining while a neighbour also abstains — the
last of which enforces a *maximal* matching, not merely a valid one. The score
is `1 - inconsistent / order`.

- `values()` is every node name plus `"None"`, not only the neighbours. The
  environment must accept a non-neighbour name and let the score judge it;
  restricting the alphabet to the true neighbours would hand the graph to an
  agent that cannot see edges.
- A Python `None` (not yet answered) counts as inconsistent. Upstream never
  sees one because it always passes strings, but comparing `None` against the
  string `"None"` falls into its "not a neighbour" branch, so this is what
  upstream computes anyway. The parity check puts `None` in the alphabet and
  confirms 0 mismatches over 55730 answer sets.
- Answers are written `(node, HAS_STATE, partner)`. `HAS_STATE` is
  single-valued and temporal, which is the right shape — one partner at a
  time, changeable — and its object is a bare node name, so it grounds to the
  same slot the `CONNECTED_TO` edges use. There is deliberately no
  `PAIRED_WITH` relation: the set is closed, and adding one would change the
  extractor's schema for every task and confound runs against vertex cover.
- `pairing_breakdown` reports mutual pairs, paired nodes, abstentions,
  unanswered nodes and the true maximum matching. Analysis only.

## `experiments/agentsnet_experiment.py`

The paired experiment. The `experiment` section of the config picks the arms
(`<sharing>` or `<sharing>:<extractor>`) and the graph grid; every arm runs on
the same graph and seed, so differences are paired by task.

- **Resumable.** Each finished run is one line in `runs.jsonl`; pointing
  `experiment.out_dir` at an old run skips what is done. Failed runs go to
  `errors.jsonl` and are retried on resume; `max_consecutive_errors` stops a
  run whose LLM server has died instead of burning through the grid.
- **Protocol lock.** `protocol.json` holds every setting except the grid
  keys (`GRID_KEYS`). Growing the grid on resume is fine; changing anything
  else is refused, because old and new runs would not be comparable.
- **Seeds** set `random` and `torch` per run. LLM sampling is not seeded, so
  repeated seeds are independent samples, not exact replays.
- **Fact quality** (`global_alignment` arms only) is scored against the true
  graph: true and false shared edges, edge recall, shared answers that match
  the environment, and facts outside `CONNECTED_TO`/`HAS_STATE`.
- **Wasted actions**: `repeated_inspections` counts Scout inspections of a
  node it already inspected; `repeated_sets` counts identical Committer sets.
- `summary.json` gives per-arm means, the perfect-solve rate, the mean score
  curve, perfect rate by graph size, and paired differences against
  `reference_arm` with 95% bootstrap intervals over tasks.

## Removed: `hemac/`

Deleted 2026-10, along with the four other AgentsNet tasks. It was copied
unchanged from v1 and never ported, so it was knowingly broken: `extractor`,
`agent`, `strategy` and `runner` needed modules that do not exist in v2
(`ash.knowledge`, `ash.fede`, and `chat` / `load_config` from
`ash.llm_providers`), and `env` wanted a config file that was never copied
over. Nothing outside the package imported it. Its findings are kept in
`~/archive/ash_docs/HEMAC_FINDINGS.md`; recover the code with
`git checkout HEAD -- ash/hemac`.

## Known issue: `canonical()` ignores the injected schema

Raised 2026-11-07 while moving relations into per-dataset schema files.

`Extractor` now receives its relation set (`relations=`) and keeps its own
`self.by_name`, but two free functions in `extractor.py` still read the
module-level `schema.BY_NAME`: `canonical()` and therefore `fact_key()`. Both are
called from `_apply`, `_from_rules` and `_valid`, so a dataset whose schema has a
symmetric relation would canonicalise with the wrong registry — AgentsNet's
`CONNECTED_TO` instead of its own.

Nothing is wrong today only because ALFWorld's schema declares no symmetric
relation, so canonicalisation is the identity there either way. It becomes a real
bug the moment an environment has a symmetric relation under a non-default
`schema`, or two environments disagree about symmetry for the same name.

The fix is to thread the relation map through both functions (`canonical(t, by_name)`
and `fact_key(t, by_name)`), with every in-class call site passing `self.by_name`.
Deferred to B2, which rewrites the ALFWorld extractor and will exercise these
paths with a non-AgentsNet schema.
