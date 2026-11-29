# Store correctness under change: implementation plan

Hand-off plan, written 2026-11-29. Read `README.md` (setup) and `docs/CODE_NOTES.md`
(code layout) first. Do not commit; the work is reviewed first. Work in your own git
worktree, not the main checkout.

**Status (2026-11-30): Part A is done and committed (`eb4f2f0`). Start at Part B.**
`AlignmentClient.record(added, removed, round_seen)` now requires the round, and a fact
sent without one counts as seen in the round just closed. Global alignment now uses
the ladder in `ConceptStore` (`c54b84c`); the default config uses
`ollama/mxbai-embed-large`, but the `ours` update rule here uses exact names, so it
needs no embedder.

## The question

After many rounds of agents uploading facts, does the shared store still describe the
world correctly? A store goes wrong in three ways:

- **stale:** it still holds a value that is no longer true (`mug 1` on `desk 1` after
  it moved);
- **contradictory:** it holds two values for something that has one (on the desk
  *and* in the fridge);
- **lost:** it deleted something that is still true.

Our system settles conflicts by the relation's declared properties
(`single_valued`, `shared_slot`, `symmetric`), with no model call. It is compared
with four other update rules, all fed **exactly the same facts**.

## Why scripted episodes

The recorded paper runs barely change the world. In 60 ALFWorld episodes, an object
is seen in two or more places 0.55 times per episode on average, and 42 episodes
have no move at all. With so little change every rule scores about the same. So the
episodes are **scripted**: no LLM agents, the same result every time, and a setting
for how much changes.

## Ground rules

- **Only Part A touches `ash/`.** Everything else lives under `experiments/`, and
  nothing in `ash/` imports from `experiments/`.
- The project's conventions hold: no code comments, a `demo()` with asserts in every
  new module, prompts in text files, configs as dataclasses.
- Every update rule reads the same cached facts with the same round-seen stamps.
  Only the rule differs.
- Only agents change the world. The agent making a change always sees it, so every
  error against the truth is a memory error, not something no memory could know.

## Layout

```text
experiments/
  memory/                   the five update rules, one interface
    __init__.py             Upload, Memory protocol, make_memory(name, ...)
    ours.py
    append_only.py
    untyped_overwrite.py
    mem0_style.py
    zep_style.py
    prompts/                mem0_update.txt, zep_invalidate.txt (with attribution)
  scenarios/                scripted episodes
    policies.py             scripted Scout, Mover, Committer
    truth.py                true state in our schema's relation names
    record.py               runs scenarios, caches extraction, writes data/consistency/
  consistency_test.py       replay: every rule on the same facts, scored per round
data/consistency/           recorded scenarios and cached facts, with manifest.json
```

## Part A: round seen (`ash/`, about half a day)

Today a fact carries no round, and the server stamps it with the round it **arrives**
(`AlignmentServer.round`, one per `aggregate`, starting at 1). So a late report of an
old value would overwrite a newer one.

**Change:** every fact carries the round it was **seen**: the runner's round index,
which starts at 0.

- `Extractor.observe` already receives `round_id`. Add `round: int` to `Delta`.
- `AlignmentClient.record(added, removed, round_seen)` keeps the round per pending
  fact. `send` puts it on each asserted fact: `(subject, relation, object, round)`.
- `AlignmentServer`:
  - `seen = min(claimed, self.round - 1)` after incrementing `self.round`, so a
    client can never claim a round that has not happened (this keeps the reason the
    server stamped rounds itself: see `CODE_NOTES.md`);
  - `support[source]` stores the round seen;
  - in `assert_fact`, a rival is deleted if its newest support is from an
    **earlier** round seen, and kept (a dispute) if from the **same** round;
  - **new:** if a rival is from a **later** round seen, the incoming fact is out of
    date. It is not stored, and it is counted in `stale_ignored`;
  - a source's own older value is still replaced by its newer one, as today.
- `FactsServer` (`text_notes/facts.py`, the newest-per-slot arm): the same
  comparison, so the old arms stay comparable.
- **Live runs must behave exactly as before:** there, a fact seen in round `r` always
  arrives in aggregate `r + 1`, so `seen = self.round - 1`. Add a test that runs
  `ash.runner`'s scripted episode and compares the final store before and after the
  change.
- Server self-tests to add:
  - a late `(mug 1, inReceptacle, desk 1)` seen in round 1 and arriving after
    `(mug 1, inReceptacle, fridge 1)` seen in round 3 leaves the fridge;
  - a claimed future round is capped;
  - same round seen means a dispute.

## Part B: scenarios (`experiments/scenarios/`, about 1.5 to 2 days)

### Policies (`policies.py`)

Each policy is a class with `decide(observation, knowledge, schema) -> dict`, so it
plugs into `ash.runner.run_protocol` unchanged, with the sharing replaced by a
recorder (below).

**ALFWorld** (`MultiAgentAlfWorld`; the Scout may `go to`, `open`, `close`,
`examine`, `look`; the Executor may `go to`, `take`, `move`, ...):
- **Scout:** visits every receptacle in sorted name order. At each one it opens it
  if it is closed and `open` is offered, then moves on. It never closes anything.
- **Mover** (the Executor): it does not solve the task. It makes `moves` seeded
  rearrangements. Each one reads the true state for an object whose receptacle is
  open or has no door, then does `go to <source>`, `take <object> from <source>`,
  `go to <target>`, `move <object> to <target>`. The target is another receptacle
  that is open or has no door. If a command is not offered, it skips to the next
  move. When it runs out of moves, it does `look`.
- `change=low`: 2 moves; `change=high`: 6 moves.
- `collide=true` (optional): the Scout's next target is the Mover's current source.
  This creates same-round disputes on purpose.
- Use ALFWorld's own `admissible_commands` text exactly. Check the real wording of
  take and move (`move X to Y` in alfworld 0.4.2) before writing the policy.

**AgentsNet** (matching and vertex cover):
- **Scout:** inspects nodes in a seeded order, each once.
- **Committer:** sets answers with a greedy solver that reads the true graph (it is
  scripted, so that is allowed). For vertex cover: `Yes` for an endpoint of each
  uncovered edge, `No` for the rest. For matching: greedy partner pairs.
- `change=low`: each node is answered once. `change=high`: from round 3 on, it also
  revises 2 answers per round (seeded), to another valid value.

**Episode length:** ALFWorld 12 rounds × 2 steps (enough for 6 moves of 4 steps).
AgentsNet 10 rounds × 2 steps, or as many as the graph needs.

### Truth (`truth.py`)

The true state at the end of each round, as triples in our schema's relation names:

- **ALFWorld** (from `AlfWorldEngine._facts()`, the PDDL state):
  - `inreceptacle(o, r)` → `(o, inReceptacle, r)`;
  - the object-in-object predicate → `(o, inReceptacleObject, ro)`;
  - `holds(agent1, o)` → `(o, holds, executor)`;
  - `opened(r)` → `(r, opened, True)`; an openable receptacle that is not opened →
    `(r, opened, False)`;
  - `ishot`, `iscool`, `isclean`, `istoggled`, `issliced` → `isHot`, `isCool`,
    `isClean`, `isToggled`, `isSliced` with value `True`.

  Check the predicate names in the PDDL (`$ALFWORLD_DATA/logic/alfred.pddl`) and use
  the same human-readable names as the observations (`AlfWorldEngine._human`).
- **AgentsNet:** `CONNECTED_TO` for every edge of a node inspected so far (both
  directions are one fact, as `symmetric` says), and `HAS_STATE` for every current
  answer.

### Recording (`record.py`, with a CLI)

```bash
python -m experiments.scenarios.record --dataset alfworld --change high --split eval
```

- Runs each episode with the scripted policies.
- **Every round** stores each agent's observation and action, and the truth.
- Then runs extraction **once** per episode, in both modes:
  - **rules** (`ash.envs.reader_for`): the main condition, so update errors are not
    mixed with extraction errors;
  - **LLM** (`ash.runner.make_extractor` with `cfg.extractor_llm`): the second
    condition.

  Stores every **upload**, the extractor's `Delta.added` per agent and round, as
  `{agent, round_seen, subject, relation, object}`.
- Writes `data/consistency/<dataset>_<change>_<split>.json` (scenarios and truth)
  and `..._facts_<rules|llm>.json`, plus `manifest.json` with hashes and the git
  commit.
- **Splits:**
  - ALFWorld `valid_seen` 0-19 (tuning) and `valid_unseen` 0-59 (evaluation);
  - AgentsNet index 3 (tuning) and indices 0-2 (evaluation), graph models ws, ba,
    dt, sizes 8 and 16.

## Part C: update rules (`experiments/memory/`, about 1.5 days)

**Interface** (`__init__.py`):

```python
@dataclass(frozen=True)
class Upload:
    source: str
    fact: Triple
    round_seen: int

class Memory(Protocol):
    def apply(self, round_id: int, uploads: list[Upload]) -> None: ...
    def triples(self) -> set[Triple]: ...
    def disputed(self) -> set[tuple[str, str]]: ...
    calls: int
    tokens: int
```

`apply` is called once per round with that round's delivered uploads.

| Rule | Behaviour |
| --- | --- |
| `ours` | the real `AlignmentServer`, exact names, through real `AlignmentClient`s (so Part A's code is what gets tested); `disputed()` from `server.disputed()` |
| `append_only` | keeps every fact ever uploaded |
| `untyped_overwrite` | a fact replaces every stored fact with the same subject and relation seen in an earlier round; same round seen keeps both |
| `mem0_style` | for each new fact: the 10 most similar stored facts by embedding; the LLM returns ADD, UPDATE (replace a listed fact with the new one), DELETE (a listed fact) or NONE, as Mem0's update step does. The prompt is Mem0's `DEFAULT_UPDATE_MEMORY_PROMPT` (mem0ai/mem0, `mem0/configs/prompts.py`, Apache-2.0), with facts written as text lines and the round seen shown. JSON-schema output with the listed IDs only |
| `zep_style` | for each new fact: the stored, still-valid facts about the same subject or object; the LLM returns the IDs it contradicts, using Graphiti's edge-invalidation prompt (getzep/graphiti, `graphiti_core/prompts/invalidate_edges.py`, Apache-2.0). Those facts get `invalid_at = round seen`; `triples()` returns valid facts only, and the new fact's `valid_at` is its round seen |

- Copy both prompts verbatim into `experiments/memory/prompts/`, with the source
  URL, commit and licence at the top of each file. Note any wording changed to fit
  triples in the file itself.
- LLM settings for both: the same model as every other component
  (`cfg.extractor_llm`), temperature 0. Embeddings from `cfg.embedder`.
- Count `calls` and prompt and reply `tokens`.

## Part D: `experiments/consistency_test.py` (about 1 day)

```bash
python experiments/consistency_test.py --dataset alfworld --change high \
    --timing late --extractor rules --rules ours,append_only,untyped_overwrite
```

Flags: `--dataset`, `--change low|high`, `--split eval|tune`, `--timing in_time|late`,
`--late-agent` (default scout), `--late-by` (default 2), `--extractor rules|llm`,
`--rules`, `--episodes` (a limit, for pilots), `--out` (default
`outputs/consistency_test/`).

**Replay:** for each episode, round by round, deliver the uploads to each rule.
`late` delivers the chosen agent's uploads `late-by` rounds after they were seen; the
round seen stays the same. After each round, score each rule's store against the
truth.

**Reference: the reachable truth.** True facts that some upload has stated at or
before this round (counting delivery). Errors against it are memory errors.

**Measures, per round, then averaged over rounds and episodes (and reported for the
last round):**
- **Stale:** the share of stored single-valued and shared-slot facts whose subject is
  in the reachable truth but whose value is not the true value.
- **Contradictions:** subjects whose slot (`relations.conflict_group`) holds two or
  more values. For `ours`, slots listed in `disputed()` are reported separately as
  disputes, not as contradictions.
- **Lost:** reachable true facts not in the store.
- **Store precision, recall, F1** against the reachable truth.
- **Answerability:** for each subject with a slot in the reachable truth, the store's
  values for that slot. Correct if there is exactly one value and it is the true one.
  No model is involved.
- **Cost:** model calls and tokens per upload.

**Statistics:** paired by episode, 95% bootstrap intervals (10,000 resamples),
ours against each other rule.

**Output:** one JSON per setting, with the flags, the data and facts hashes, the git
commit, and per-rule results.

## Self-tests

- `policies.py`: on a `FakeEngine` (see `ash/envs/alfworld/multi.py`), the Scout
  visits every receptacle once, and the Mover's moves change the true state as
  planned.
- `truth.py`: PDDL facts map to the right triples, `holds` to the executor, and
  closed receptacles give `opened False`.
- `record.py`: recording the same episode twice gives the same hash.
- Each memory rule, on hand-made uploads:
  - the worked example (desk → held → fridge) ends with exactly the table in
    `docs/EXPERIMENT_PLAN.md` (RQ1, "Worked example");
  - a late old value never wins for `ours`;
  - `mem0_style` and `zep_style` with a scripted LLM apply ADD, UPDATE, DELETE and
    invalidation correctly.
- `consistency_test.py`: on a tiny hand-made episode, every measure has its expected
  value.

## Order and pilot

1. Part A (it changes `ash/`, so review it first).
2. Parts B and C, which don't depend on each other.
3. Part D.
4. **Pilot:** 5 tuning episodes per dataset, `change=high`, both timings, rules
   extractor, the three rules without a model. Then the same with `mem0_style` and
   `zep_style`, through vLLM or Ollama.

## Out of scope

- Live runs with belief probes (a separate experiment).
- Tuning anything on evaluation episodes.
- Changing the property rules themselves.
