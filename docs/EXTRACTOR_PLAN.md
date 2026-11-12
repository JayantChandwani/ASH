# Extractor upgrade: implementation plan

Date: 2026-11-12. Status: planned. Base: the commit that contains `ash/prompts/`
(prompt text files, StateAct agents, early stop after a win). Do not start on an
uncommitted tree.

## Rules for the implementer

- Repo `/home/garam_icecream/QMUL/ASH`. Python via `scripts/python_env.sh`
  (`PYTHON`, an active venv, `.venv`, or `conda run -n qmul`).
- One part at a time, in the order below. Run that part's checks and report before
  starting the next.
- No code comments. Match the surrounding style. Every module keeps its `demo()`
  self-test; add asserts there.
- Do not commit, stage or push. Do not touch `ash/hemac/` or `archive/`.
- Stop and ask if anything here conflicts with the code.

## Why

In the overnight AgentsNet matching run, our arm with the LLM extractor
(`global_alignment:llm`) shared 365 edges, 139 of them false (38%). The Committer
uploaded 118 edges although it never sees one (it turned "Tyler answered Cheryl" into
an edge, and once wrote `(Cheryl, CONNECTED_TO, committer)`). About 30% of the Scout's
edges were false: it mixed nodes from earlier inspections into the newest one.

The rules extractor (`global_alignment:rules`) is exact on AgentsNet and on ALFWorld's
template text, so it is the answer key for measuring the LLM extractor.

## What the literature does (followed here)

- **Graphiti / Zep** (arXiv 2501.13956): the extraction prompt has
  `PREVIOUS_MESSAGES` (context only) and `CURRENT_MESSAGE` (the only source of facts);
  existing facts are not shown; edges naming entities outside its entity list are
  rejected.
- **Mem0** (arXiv 2504.19413): extraction sees a summary, recent messages and the new
  message; existing memories are not shown to extraction, only to a separate update
  step.
- **GoLLIE** (ICLR 2024): a written guideline per label (definition plus examples)
  improves extraction.

## Part 1: the test bench (build first)

New script `experiments/extraction_bench.py`, a Hydra entry point using the same config
as `experiments/agentsnet_experiment.py` (`config_path="../ash/configs"`,
`config_name="config"`), so `datasets=...`, `env.task=...`, `extractor_llm.*` and the
new `extractor.*` flags work as overrides. Add a `bench` section to `ash/config.py` and
`config.yaml`: `traj_dirs: list[str]`, `max_steps: int = 0` (0 means all), `out: str`.

Input: trajectory files `<run>/traj/*.jsonl` written by the experiment runner. Line 1
is a header `{run_id, goal, roles}`; every other line is a step with `round`, `role`,
`observation` (what the role saw before acting) and `action`. Only use files from
tuning tasks (AgentsNet graph index 3, ALFWorld `valid_seen`).

Replay, per trajectory file and per role, keeping step order:
1. Let `o_0 .. o_n` be that role's observations and `a_0 .. a_n` its actions.
2. Build one LLM extractor (`extractor.mode=llm`, same construction as
   `ash/agentsnet/runner.make_extractor`) and one rules reader (`ash.envs.reader_for`).
3. Call `llm.observe(role, round, o_0, action=None)`, then for i >= 1
   `llm.observe(role, round_i, o_i, action=a_{i-1})`.
4. Truth for step i: `truth_i = {fact_key(t) for t in read(o_i)}` after `_valid`;
   `new_truth_i = truth_i` minus the union of all earlier `truth_j` for that role.

Metrics, per relation and per role, summed over all files:
- `llm_facts`: facts in `delta.added`.
- `precision`: share of `delta.added` keys at step i that are in `truth_i`.
- `stale`: share that are in an earlier `truth_j` but not in `truth_i`.
- `recall`: share of `new_truth_i` keys present in the extractor's own facts after
  step i.
- `ungrounded`: facts dropped by the grounding filter (Part 4).
- `forbidden`: facts whose relation the role can never observe. For AgentsNet:
  `CONNECTED_TO` written by the Committer. Put this in a small per-dataset map in the
  bench script.
- Totals: LLM calls, prompt and reply characters.

Output: `summary.json` in `bench.out`, plus a printed table, one row per
(role, relation).

Checks: run on 2 tuning trajectories with the current extractor and confirm the
numbers look like the overnight run (many false Committer edges). Report the table.

## Part 2: switches, so every change is measured separately

Add to `ExtractorConfig` in `ash/extractor.py` and to `config.yaml`:
- `layout: newest | window`: `window` is today's prompt; `newest` is Part 3.
- `show_own_facts: bool`: whether the prompt lists the agent's current facts.
- `guidelines: bool`: whether relation guidelines are shown (Part 3).
- `grounding: bool`: whether the grounding filter runs (Part 4).
- `ignore_keys: list[str] = ["terms", "score"]`: observation keys left out of the
  grounding check.

Pass them through `make_extractor`. Final defaults are chosen from bench results; until
then the defaults reproduce today's behaviour (`window`, `true`, `false`, `false`).

Checks: the bench numbers with the defaults match Part 1's.

## Part 3: newest-observation layout and relation guidelines

Layout `newest` in `Extractor._prompt`, in this order:
1. "The agent's role and task:" (as today, from `contexts`).
2. "Earlier steps (context only, do not extract from them):" the previous
   `window - 1` units, same JSON as today.
3. "Newest step (extract facts only from this):" the latest unit (before, action,
   after).
4. "Relations you may use:" `relations.describe(...)`, with guidelines if
   `guidelines` is on.
5. The agent's current facts only if `show_own_facts` is on. Duplicates are already
   skipped in `_apply`, so they are not needed for that.

The system prompt is already in `ash/prompts/extractor.txt`; change it only if needed
and keep it the same for every environment.

Guidelines: add an optional `guideline` field per relation in the schema files
(`ash/global_alignment/schemas/*.yaml`) and to `Relation` in `relations.py`. Format:
one sentence of definition, then `Counts:` one example observation fragment with the
fact it gives, then `Does not count:` one fragment that must give no fact of this
relation. `describe()` prints the guideline under the relation when asked.
`plain()` keeps `guideline` (it only switches properties off). Write guidelines for
every relation in `agentsnet.yaml`, `alfworld.yaml` and `webshop.yaml`. For example:

- `CONNECTED_TO`: "Two nodes are neighbours, read from an inspection. Counts: 'The
  scout inspected Tyler, whose neighbours are Cheryl, Samantha' gives (Tyler,
  CONNECTED_TO, Cheryl). Does not count: an answer such as 'answered Tyler: Cheryl' is
  never an edge."
- `HAS_STATE`: "A node's current answer; the object is the answer value."
- ALFWorld `holds`: the object is the agent carrying the subject.

Checks: demo asserts that `newest` puts only the latest unit under the extraction
heading, that own facts appear only when switched on, and that guidelines appear only
when switched on. Bench table for `layout=newest`, then also `guidelines=true`.

## Part 4: grounding filter

In `Extractor`, after `_valid`, LLM mode only: drop a fact unless both subject and
object appear, case-insensitive, in the newest observation's text. The text is
`json.dumps` of the observation without the keys in `ignore_keys`. Always allowed:
the agent's own role name (`observation["agent"]`), and an object listed in the
relation's `values`.

Add an optional `values` list per relation to the schema files for relations whose
object is a fixed literal that need not appear in the text: ALFWorld `opened`
`[True, False]`, `isHot`, `isCool`, `isClean`, `isToggled`, `isSliced` `[True]`. Check
the readers in `ash/alfworld/extractor.py` and `ash/webshop/extractor.py` for the exact
literals they write. Count drops in a new `self.ungrounded`, separate from `dropped`.

Checks: demo asserts that (a) an entity absent from the newest observation is dropped,
(b) a name present only under `terms` is dropped, (c) the agent's role name is allowed,
(d) a declared value is allowed. Bench table with `grounding=true`.

## Part 5: choose defaults and report

Run the bench on AgentsNet matching and vertex cover (tuning graphs) and ALFWorld
(`valid_seen`, a few games) for these settings:
1. today (`window`, own facts, no guidelines, no grounding)
2. `newest`, no own facts
3. 2 + guidelines
4. 3 + grounding

Targets: false edges under 5%, Committer `CONNECTED_TO` 0, recall at least 90% of
setting 1's recall. Set the defaults in `config.yaml` to the best setting, and report
the four tables side by side.

## Getting trajectories

- AgentsNet: the server check in `outputs/check/matching_echo_fix/traj/` (matching,
  size 16, index 3). For vertex cover, run the same command with
  `env.task=vertex_cover` and a short budget.
- ALFWorld: on the laptop with local Ollama, for example
  `bash scripts/run_ladder.sh alfworld "experiment.arms=[none]"
  alfworld.train_eval=eval_in_distribution "experiment.games=[0,1,2,3]"
  simulation.global_rounds=6 simulation.local_epochs=2
  agent_llm.model=ollama/qwen2.5:7b agent_llm.api_base=http://localhost:11434
  agent_llm.num_ctx=8192 experiment.out_dir=/tmp/bench_traj/alfworld`
  (any arm works; only the observations are replayed).
- WebShop: skip; its rules reader is not a reliable answer key.

## Not in this plan

Arm B (LLM notes) for RQ2 comes later. When it is built, it must use the same
`newest` layout and the same care, so C versus B differs only in output form.
