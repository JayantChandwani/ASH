# Code notes — the "why" behind `ash/`

Rationale that used to live in module docstrings. Only non-obvious
decisions, invariants and traps are recorded; anything the code already
says clearly is not repeated. Kept separate from the code so a reader can
follow the implementation without prose in the way.

## `global_alignment/relations.py`

- Closed tuple. Its **order is the protocol**: it is the relation scorer's
  output axes and the uplink encoding, so nothing in training moves it and
  new relations must be appended.
- Local predicates map onto these by **exact name match**; mismatches are
  dropped silently (see `client.send`).
- `kind` — `environmental` (what the world is like) vs `causal` (how things
  affect each other). **Only causal relations are the strategic knowledge
  agents share**; `extractor.CAUSAL` is derived from this field.
- `temporal` — the object can change during a run, so the newest observation
  replaces the old one. This is the only property the extractor reads.
- `single_valued` — a subject has at most one object at a time.
- `symmetric` — `(a, r, b)` also means `(b, r, a)`.
- `description` — the one-line meaning extractors must follow, so two agents
  never state the same fact with different relations.
- **Trap: `single_valued` and `symmetric` are declared but no code reads
  them.** They are documentation. `CONNECTED_TO` is the only symmetric
  relation; `LOCATED_AT`, `HAS_STATE`, `PART_OF` are single-valued.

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
package's hyperparameters — `attach_distance`, `scorer_learning_rate`,
`scorer_epochs`, `ppr_damping`, `ppr_iterations` — all Hydra-configurable from
`ash/configs/config.yaml` under `alignment:`.

State: one `ConceptStore`, a lazily built relation scorer
(`Linear(2d,64) → ReLU → Linear(64, len(RELATIONS))`) plus Adam, an
`evidence` log, `_seen` dedup set, `_known_words` (`(source, word) → slot`),
`relation_sums` / `relation_counts`, and grounded `triples`.

`aggregate`:

1. semantic grounding — reuse `_known_words`, else `attach_or_mint`;
2. fold triples, deduping on `(source, s, r, o)` — the source is part of the
   key, so a static re-send from one client adds no evidence while the same
   fact from a second client does;
3. re-pad every relation matrix whenever the slot count grows;
4. train the scorer on prototype pairs, `scorer_epochs` times.

- `relation_matrices()` returns **running means** (`sum / count`), not sums.
- `belief()` assumes one object per `(subject, relation)`. That is wrong for
  these relations, where a subject legitimately has many — it is unused.
- Only the observed direction is written into a matrix (`E[s, o] = 1.0`), so
  `G[r][i, j]` and `G[r][j, i]` are independent and symmetric relations have
  their evidence split across the diagonal. Nothing decays; counts only rise.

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

Uplink payload is `{source, entities: [(name, emb, gloss)], triples:
[(s, rel_index, o)]}`. Triples whose predicate is not in `RELATIONS` are
**dropped silently** — the debug log reports `n/mappable`, but it is not an
error.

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

`KGStore.snapshot()` renders exact state as `{nodes, edges}`, and
**whatever fields `Triple` has are carried through** — so adding a field to
`Triple` needs no change here. `NoteStore.snapshot()` gives one node per
note and no edges, so the viewer draws notes too.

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

PlugMem-style, three layers:

- **episodic** — `units`, one per observation. Stays on the client; only
  triples ever leave.
- **semantic** — `observe` diffs the current read against the last one. A
  fact is retracted **only if its relation is `temporal`**: a neighbour not
  seen this time has not stopped being a neighbour. So `read` must report
  everything the agent currently sees, every time.
- **procedural** — `learn` asks an LLM for **causal triples only**, given
  the recent window of units and the causal triples already written.

`end_episode` takes back the whole world of the finished episode but keeps
the units and the learned causal triples: the world ends, what was learned
stays. `_valid` counts rejects in `dropped`, which is the tidiness metric
for a reader.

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

## `fl/`

- `FLClient.receive` / `fit` / `send` fix only the **directions** of
  communication. Only `send` leaves the client.
- `FLServer.aggregate` / `broadcast` are the mirror image. Payload schemas
  and round order belong to the method and the dataset.
- `run_simulation` loops `global_rounds`, seeds the stdlib RNG and collects
  per-round results. It is deliberately torch-free and payload-agnostic: the
  dataset owns the round and passes it in as `round_fn`.
- `fl/client.py` and `fl/__init__.py` carry a lazy `__getattr__` that
  resolves `FedClient` / `FedServer` on first access, so checkpoints pickled
  under the old `ash.fede` paths still unpickle. Importing `fede` at module
  top would be circular.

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

The environment **only simulates the world**: no LLM, and no way for agents
to talk to each other. Everything agents learn from one another goes through
the federated knowledge graph.

- An agent observes **only itself and its neighbours** — asserted by
  `testing.check_common`.
- **Every agent has exactly one decider.** A sensor is answered for by one
  home committer among its committer neighbours; a sensor with no committer
  neighbour is promoted.
- Sensors have no action at all (`action_schema` returns `None`).
- A committer's action is all-or-nothing: one answer for every name in its
  cluster, or nothing. Anything else is rejected and counted.
- **Roles are a coin flip on purpose.** A perfect score happens exactly when
  the No agents form a *maximal independent set*, so a role split derived
  from a cover would hand agents the answer.
- Answers are revisable at any time; the score is whatever stands when asked.
- Node ids must be exactly `0..n-1`, because answers are indexed by node id.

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

## `hemac/`

- **HeMAC is knowingly broken in v2 and is planned for removal.** It was
  copied unchanged from v1 so it is not lost, and never ported: `extractor`,
  `agent`, `strategy` and `runner` fail to import because they need modules
  that do not exist in v2 (`ash.knowledge`, `ash.fede`, and `chat` /
  `load_config` from `ash.llm_providers`). `env` imports but has not been run
  under v2. `hemac/__init__.py` raises a warning at import saying so — three
  of its four self-checks fail for this reason and it is expected.
- `extractor.py` field layouts are the actual observation schemas and differ
  per role (observer 11, drone 11, provisioner 8). Verified against the
  `hemac` package; the offsets are load-bearing.
- Provisioners are road-bound, so a fixed position is a **road-node id**, not
  a coordinate, unlike every other agent.
- `strategy.py` `LEXICON` is the fixed set of verbs allowed to leave a
  client; environmental predicates stay private. Kind is derived from the
  predicate and never stored.
- `agent.py` `MENUS` are the per-role action spaces, and the role menus are
  **disjoint** by design. The LLM picks a semantic action and the agent layer
  translates it to the numeric action the env wants.
