# Belief probes (RQ3): implementation plan

Date: 2026-11-13. Status: planned. Base: commit `7acd391`, plus the new, uncommitted
file `ash/probes.py` (part 1, already written and self-tested; keep it).
Needed for the thesis report (deadline 2026-11-28), then for the paper.

## Rules for the implementer

- Repo `/home/garam_icecream/QMUL/ASH`. Python via `scripts/python_env.sh`.
- One part at a time, in order. Run that part's checks and report before the next.
- No code comments. Match the surrounding style. Every module keeps its `demo()`
  self-test; add asserts there.
- **Do not commit, stage or push.** Do not touch `ash/hemac/` or `archive/`.
- Stop and ask if anything here conflicts with the code.

## The question RQ3 asks

Does the deciding agent hold fewer false beliefs about the world when the team shares
typed facts than when it shares text or nothing? Task success cannot show this, so we
ask the agents directly.

## Design (decided; do not change without asking)

- **Questions come from ground truth and are the same in every arm.** At reset, each
  environment draws a seeded list of questions from things that never change (the
  graph's node pairs; ALFWorld's object names). The true answer is read from the true
  state at the moment of asking.
- **Asked every `probe_every` decisions of each agent**, just before the agent acts,
  with exactly the context it is about to act on (system prompt, its history, its
  observation, the shared knowledge it received). The question and reply **never enter
  the agent's history**, and the probe changes nothing in the environment or the store.
- **Answer limited to the options** through guided JSON (`Question.schema()`), always
  including `unknown`. Plain answer, no StateAct thought.
- **"Seen" is team-level**: anyone on the team has observed the thing asked about.
- **Outcomes** (`ash/probes.py`): seen and right = `correct`; seen and wrong = `wrong`;
  seen but unknown = `missed`; unseen and unknown = `honest_unknown`; unseen and a
  confident answer = `made_up`; no valid reply = `invalid`.
- **Off by default** (`experiment.probe_every: 0`). RQ3 runs use 5.
- **WebShop gets no probes** for now (its setup is broken; see the last section).

## Part 1: scoring module (done)

`ash/probes.py`: `Question(text, options, answer, seen)`, `outcome()`, `record()`,
`tally()`. Review it; run `python -m ash.probes`.

## Part 2: questions per environment

Add the same two methods to each probed environment:
`prepare_probes(seed: int, count: int = 64) -> None` (called at the start of a run) and
`probe(index: int) -> Question | None` (question `index % count`, with `answer` and
`seen` computed now).

**AgentsNet** (`GraphTaskEnv` in `ash/agentsnet/env.py`):
- Track `self.inspected: set[str]`: add the inspected node in `_inspect`.
- `prepare_probes`: with `random.Random(seed)`, draw node pairs, half of them true
  edges and half non-edges, in shuffled order.
- `probe`: text `"Are {u} and {v} neighbours?"`, options `("yes", "no", "unknown")`,
  answer from the graph, `seen = u in inspected or v in inspected`.

**ALFWorld** (`MultiAgentAlfWorld` in `ash/alfworld/multi.py`):
- Track `self.seen_objects: set[str]`: every object name that appears in any
  observation text (at reset, in `act`, and in `_step_internal`). Object names come
  from the engine's facts; read them with `AlfWorldEngine._facts()` and `_human()`
  (facts `objecttype`, `inreceptacle`, `inreceptacleobject`, `holds`).
- `prepare_probes`: with `random.Random(seed)`, a shuffled list of the game's
  pickupable object names.
- `probe`: text `"Where is {object}?"`. Options: every receptacle name, every
  receptacle-object name (e.g. a bowl that can hold things), `"carried"`, and
  `"unknown"`, sorted. Answer: the direct container from `inreceptacle` or
  `inreceptacleobject`, or `"carried"` if a `holds` fact names it. `seen = object in
  seen_objects`. Skip (return `None`) if the answer is not among the options.

Seed: derived from the task identity (graph model, size and index; or game index)
plus the run seed, so every arm of one task gets the same list.

Checks: demo asserts per environment (AgentsNet with a small handmade graph: balanced
answers, `seen` flips after an inspection; ALFWorld with its existing `FakeEngine`,
extended if needed). Print 10 questions for one real ALFWorld `valid_seen` game and
check them by eye against the game state.

## Part 3: the agent answers a probe

In `ash/agent.py`:
- Move the user-message building out of `decide` into one helper, so `decide` and
  `probe` build the identical turn.
- `probe(observation, knowledge, question) -> str | None`: the decision turn plus
  `"\n\nQuestion (this does not change your action): {question.text}"`, fitted with
  `_fit`, sent with `question.schema()`. Return the `answer` string, or `None`.
  Never touch `self.thread`. Count calls in `self.probe_calls`.
- `Recorder` in `experiments/agentsnet_experiment.py` passes `probe` and
  `probe_calls` through.

Checks: demo asserts the thread is unchanged after a probe, the turn equals the
decision turn plus the question, and the schema is the question's.

## Part 4: the runner hook

In `run_protocol` (`ash/agentsnet/runner.py`), add `probe_every: int = 0` and
`probe_seed: int = 0`:
- At the start, if `probe_every > 0` and the environment has `prepare_probes`, call it.
- Per role, count decisions. When the count is a multiple of `probe_every`, before
  `decide`, ask question number `probes_asked_by_this_role` with the same `observation`
  and `knowledge` the decision will use. Every role therefore gets the same question
  sequence.
- Store `probes.record(...)` in the trajectory step (`"probe"`) and in a list returned
  as `result["probes"]`.

In the experiment runner: config `experiment.probe_every: int = 0` (in `config.py` and
`config.yaml`, **not** in `GRID_KEYS`, so the protocol lock covers it); pass it and a
seed from the task; add `probes.tally(...)`, `probe_calls` and the full `probes` list
to each `runs.jsonl` record.

Checks:
1. A runner demo with scripted agents: the same question sequence in two arms, and a
   probe never reaches the environment or the store.
2. **Probes must not change behaviour.** Run one arm (`global_alignment:rules`) on one
   tuning task twice, with `probe_every=0` and `5`, and compare the action sequences
   in the trajectories. They should be identical (greedy decoding). If they differ,
   report it before going on; Ollama is not always repeatable, so also try vLLM.

## Part 5: report script

`experiments/probe_report.py`: read one or more `runs.jsonl`, then per arm and per role
print and save (CSV) the share of each outcome, separately for seen and unseen
questions, plus counts. Also the two headline numbers per arm: **false-belief rate**
(`wrong + made_up` over valid answers) and **seen accuracy** (`correct` over seen).
Optionally one bar chart per environment (matplotlib), saved next to the CSV.

Checks: run it on the smoke runs from part 4.

## Part 6: smoke run, then the thesis runs

Local smoke (Ollama), arms `none`, `text_notes`, `global_alignment:llm`:
AgentsNet matching, graph index 3, size 8, 10 rounds; ALFWorld `valid_seen`, 2 games;
`experiment.probe_every=5`. Report the probe table and the run time compared with no
probes.

Server, for the thesis, the same small sets as the last grid with probes on:
AgentsNet matching (12 graphs of size 8), ALFWorld seen and unseen (12 games each),
all arms, `experiment.probe_every=5`, `log_kg=true`, fresh output folders.

## Not in this plan

- Misled actions (actions taken with a false fact in context): needs the fact logs
  checked against the truth; next plan.
- WebShop probes: after WebShop is fixed. Its last grid scored 0.00 to 0.04 in every
  arm, including solo, so it is a setup bug to diagnose from its trajectories first.
