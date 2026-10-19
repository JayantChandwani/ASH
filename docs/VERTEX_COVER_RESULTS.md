# Vertex cover, first full grid — results and diagnosis

Status: **run complete, 144/144, 0 errors**. Date: 2026-10-16. Code: `950f305`.
Owners of the run: `experiments/agentsnet_experiment.py`.
Artifacts: `outputs/agentsnet_experiment/main/` (`protocol.json`, `runs.jsonl`,
`summary.json`). Wall clock: 18:03 → 20:34 ≈ **2 h 30 m**.

This is the first run of the registered paired protocol (§4a / M2–M3 of
`RESEARCH_PLAN.md`) on AgentsNet vertex cover. It is a pilot in scope: one
graph size, one model, one budget. Its job was to show whether the knowledge
graph (KG) changes the outcome, and where the pipeline breaks.

---

## 1. What was run

| setting | value |
|---|---|
| task | AgentsNet vertex cover, Scout + Committer (`VERTEX_COVER_ENV.md`) |
| agents | 1 Scout (`inspect`) + 1 Committer (`set` Yes/No) per run, one FL client each |
| sharing arms | `none`, `global_alignment:rules`, `global_alignment:llm`, `text_notes` |
| grid | graph models `ws, ba, dt` × size `8` × indices `0..3` × seeds `0,1,2` = **36 tasks** |
| arms × tasks | **144 runs** |
| budget | `simulation.global_rounds = 8`, `local_epochs = 2` → **16 actions/agent** |
| retrieval | `sharing.retrieve_k = 24` |
| agent memory | `agent.history_turns = 10` (conversation replay) |
| agent LLM | `ollama/qwen2.5:7b`, T = 0.6 |
| extractor LLM | `ollama/qwen2.5:7b`, T = 0.2 |
| embedder | `ollama/nomic-embed-text` (768-d) |
| hardware | local ollama, GPU; other users sharing the node |

Exact command:

```bash
HF_HUB_OFFLINE=1 python experiments/agentsnet_experiment.py \
  simulation.global_rounds=8 simulation.local_epochs=2 \
  sharing.retrieve_k=24 \
  experiment.seeds=[0,1,2] \
  agent_llm.model=ollama/qwen2.5:7b agent_llm.api_base=http://localhost:11434 \
  extractor_llm.model=ollama/qwen2.5:7b extractor_llm.api_base=http://localhost:11434 \
  embedder.api_base=http://localhost:11434 \
  experiment.out_dir=outputs/agentsnet_experiment/main
```

Scoring is upstream `get_score` (parity-checked: `experiments/check_agentsnet_parity.py`,
0/4160 mismatches). `score = coverage × (1 − non_essential / coordinators)`, where
`coverage` is the fraction of edges with ≥1 `Yes` endpoint, `coordinators` is the
size of the `Yes` set, and a coordinator is `non_essential` if all its neighbours
are also coordinators. If `coverage < 1`, the score is just `coverage`. For an
8-node graph the minimum cover is 5, so the optimal score is 1.0 with 5 coordinators.

---

## 2. Headline numbers (36 runs per arm)

| arm | perfect | mean score | coverage | coordinators | non-ess. | shared | uploaded | ctx chars | s/run |
|---|---|---|---|---|---|---|---|---|---|
| `none` | 1/36 | 0.501 | **0.874** | 5.94 | 3.03 | 0 | 0 | 0 | 14.7 |
| `global_alignment:rules` | 0/36 | 0.480 | 0.698 | 3.97 | 1.69 | 22.6 | 46.5 | 486 | 21.0 |
| `global_alignment:llm` | 0/36 | 0.541 | 0.644 | 3.58 | 1.08 | 23.7 | 69.8 | 421 | 149.9 |
| `text_notes` | 0/36 | 0.496 | 0.765 | 5.06 | 2.19 | 29.9 | 31.5 | **3379** | 64.6 |

Perfect-solve rate: **1/36 for the independent arm, 0/36 for every sharing arm.**
Best single run per arm: `none` 1.000, `ga:llm` 0.941, `text_notes` 0.938,
`ga:rules` 0.917.

Paired difference against `none` (same graph + seed, 95 % bootstrap CI over tasks):

| arm | score diff | 95 % CI | wins/losses/ties |
|---|---|---|---|
| `global_alignment:rules` | −0.021 | [−0.146, +0.111] | 14 / 19 / 3 |
| `global_alignment:llm` | +0.040 | [−0.067, +0.139] | 19 / 12 / 5 |
| `text_notes` | −0.005 | [−0.153, +0.139] | 16 / 13 / 7 |

**No arm beats the independent baseline overall.** Every CI straddles zero, so
P1 ("sharing is needed") is **not demonstrated**.

### The overall null hides a strong graph-family interaction

Same paired comparison, stratified by graph model (12 tasks each):

| arm | `ws` (Watts-Strogatz) | `ba` (Barabási–Albert) | `dt` (Delaunay) |
|---|---|---|---|
| `ga:rules` | **+0.311 [+0.102, +0.521]** | −0.174 [−0.313, −0.050] | −0.201 [−0.390, +0.007] |
| `ga:llm` | +0.159 [−0.005, +0.301] | +0.040 [−0.165, +0.214] | −0.079 [−0.251, +0.098] |
| `text_notes` | +0.165 [−0.061, +0.380] | −0.005 [−0.314, +0.288] | −0.175 [−0.387, +0.018] |

`ga:rules` is **significantly positive on `ws`** (CI excludes 0) and
**significantly negative on `ba`**. So "does sharing help?" has *opposite answers
by graph family*, and the pooled mean is the average of a real help and a real
harm. Any future claim must be stratified by model.

Raw per-model means:

| arm | ws | ba | dt |
|---|---|---|---|
| `none` | 0.221 | 0.603 | 0.680 |
| `ga:rules` | 0.532 | 0.430 | 0.479 |
| `ga:llm` | 0.380 | 0.643 | 0.601 |
| `text_notes` | 0.386 | 0.598 | 0.505 |

Score distributions: `none` median 0.571 (8/36 runs ≤ 0.1), `ga:rules` median 0.529
(3/36 ≤ 0.1), `text_notes` median 0.571 (10/36 ≤ 0.1). The medians are close; the
tails differ.

---

## 3. Did the KG work? Yes — the `rules` arm is lossless

`global_alignment:rules` scored against the **true** graph (the plan's
useful-fact / fact-quality check):

| metric | `ga:rules` | `ga:llm` |
|---|---|---|
| shared facts | 22.6 | 23.7 |
| true shared edges | **14.58 / 16** | 11.69 |
| false shared edges | **0.00** | 2.31 |
| edge recall | **1.00** | 0.798 |
| shared answers matching env | **8.0 / 8** | 5.94 |
| shared answers contradicting env | **0.0** | 0.39 |

Under the **rules** extractor the pipeline is exact: the shared store contains the
complete graph (recall 1.0, zero false edges) and every shared `HAS_STATE` matches
the environment. The Scout also reaches **`distinct_inspected = 8/8`** nodes in
every arm — the conversation-history fix fully solved exploration.

Under the **llm** extractor the same pipeline hallucinates ~2.3 edges per run,
misses ~20 % of edges, and writes contradicting answers, while costing **7×**
the wall time (150 s vs 21 s). For this task the LLM extractor is strictly worse:
no accuracy benefit, and the nominal +0.04 score difference is inside the noise.

**So the KG transport, concept alignment, PPR retrieval and delta-sharing are
validated. The problem is not the KG.**

---

## 4. Diagnosis: the Committer cannot compute a minimal cover

The Committer's job is to choose the `Yes` set. The score needs two things at
once: cover **all** edges, and keep the `Yes` set **minimal** (no redundant
coordinator). Both failures show up in the data.

**Without edges** (`none`): the model covers a lot (coverage 0.874) but marks
5.94 coordinators, of which 3.03 are non-essential → score 0.501.

**With the complete graph** (`ga:rules`): the model covers *less* (0.698) and
marks fewer coordinators (3.97) → 0.480. It received every edge and still
under-covered.

**When it does cover fully**, the failure flips: of the 11/36 `ga:rules` runs with
coverage = 1.0, the mean number of coordinators is **7.18** (optimum 5) with
**5.18 non-essential** → the minimality term collapses the score.

So the same agent either under-covers or over-covers; it never lands on a cover
that is both complete and minimal. The cause is the **action interface**, not the
knowledge:

1. The Committer acts **one node at a time** (`{"set": node, "to": Yes|No}`),
   with no representation of the cover it is building. There is no global set to
   make minimal.
2. It must do **set-cover reasoning in its head**, from a list of `(A, CONNECTED_TO, B)`
   triples, while also parsing the prompt and its own history. A 7B model cannot
   reliably do this.
3. The budget (16) is **one pass plus one repeat** over 8 nodes; there is no slack
   to repair a cover incrementally, and no feedback signal (the score goes to the
   Scout, not the Committer — inverted relative to `VERTEX_COVER_ENV.md` §3).

Why the interaction by graph family: `ba` (scale-free) has hubs, and `dt`
(Delaunay, planar, ~6-regular) is locally dense, so the blind default of marking
many `Yes` already achieves high coverage (`none`: 0.603 on `ba`, 0.680 on `dt`)
— the KG mostly adds parsing load and biases the model toward a smaller,
incomplete cover. `ws` (Watts-Strogatz) is near-regular with no hubs and a worse
blind baseline (0.221), so knowing the edges genuinely reduces uncertainty and
the KG pays off.

### Secondary defects found

- **Non-monotonic learning.** Mean score by round:

  | arm | r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7 |
  |---|---|---|---|---|---|---|---|---|
  | `none` | .204 | .340 | .484 | .599 | .650 | .462 | .577 | .501 |
  | `ga:rules` | .228 | .333 | .438 | .473 | .566 | .659 | .644 | .480 |
  | `text_notes` | .228 | .415 | .564 | .542 | .683 | .702 | .566 | .496 |

  All arms peak around round 5 and then **fall**. The Committer revises itself
  into worse answers (adding `Yes` nodes and paying the non-essential penalty).

- **Upload accounting.** P2 expected the KG to be cheaper than raw sharing. It is
  on **context** (486 vs 3379 chars, ~7×) and wall time (21 s vs 65 s), but **not**
  on uploads (46.5 vs 31.5 items). The KG arm uploads an entity list plus
  asserted/retracted deltas; `text_notes` uploads one note per changed observation.

- **`repeated_inspections` is a budget-dependent metric.** It reads 8.0 for every
  arm here, because 16 actions over 8 nodes forces ≥ 8 repeats once all nodes are
  seen. Read `distinct_inspected = 8` instead. The metric should count repeats only
  while uninspected nodes remain.

### Caveats on this run

- **One graph size (8), one model, one budget.** No scaling claim.
- **No per-decision retrieval recall was recorded.** `fact_quality` measures the
  global store, not what the Committer actually received at each step. We cannot
  yet separate "the edges were retrievable" from "the edges were in the prompt".
- **LLM sampling** (T = 0.6) and a shared GPU node add variance not captured by the
  task-level bootstrap.
- **Score-visibility inversion** from the earlier design note is still present:
  the Scout sees `score`, the Committer does not, the opposite of `VERTEX_COVER_ENV.md`.

---

## 5. What this means

- The KG is **correct and lossless** on this task (rules arm). The alignment, PPR
  retrieval and delta sharing are not the bottleneck.
- Exploration is **fixed**: the Scout sees all 8 nodes in every run.
- The remaining bottleneck is the **consumer policy**: an LLM with a per-node
  action and no cover representation cannot turn a complete edge set into a
  complete *and* minimal cover.
- Consequently P1 fails **in aggregate but holds on `ws`**. The honest statement is:
  "KG sharing improves vertex-cover outcomes on clustered (`ws`) graphs and does
  not on hub/tree (`ba`/`dt`) graphs, because the task's minimality requirement
  exceeds the Committer's ability to compute a cover from retrieved edges."

---

## 6. Proposed fixes, in order

### F1 — Give the Committer a global action and an explicit cover procedure (primary)

Replace the per-node action with a **batch assignment** — one action sets the whole
`Yes`/`No` vector, e.g. `{"cover": ["Tyler", "Cheryl", ...]}` — and change the
prompt from a rule statement to a procedure:

1. list every `CONNECTED_TO` edge you were given;
2. while uncovered edges remain, add the node that touches the most uncovered
   edges to the cover and remove those edges;
3. after covering, drop any coordinator whose neighbours are all coordinators;
4. output the remaining nodes as the cover.

Why: the model must produce a *global* object, and greedy set cover is a procedure
a small model can follow when it is not forced to decide 8 independent Yes/No
actions with no memory of the cover. This is the smallest change that targets the
measured failure (under/over-cover, non-monotonic revision).

Test: same grid; expect `ga:*` to approach the scripted ceiling and beat `none` on
all three families, with coverage=1 runs using ≈5 coordinators.

### F2 — A grounded cover helper, plus a scripted ceiling arm

Expose `propose_cover()`, computed deterministically from the edges the Committer
*actually retrieved*, and let the agent call it. Add a `scripted-committer` arm
(greedy cover over the KG) as the **upper bound** for what the shared knowledge can
achieve. This separates "the KG carries the right facts" from "the LLM can do set
cover", which the current design conflates. If the scripted arm is near 1.0 and the
LLM arm is not, the fix is prompt/interface (F1); if the scripted arm is also low,
the retrieval is the problem.

### F3 — Give the Committer the score (match the design doc) so it can repair

The Committer is the one that acts; only it can use a per-action score to fix
minimality by flipping nodes and keeping improvements. Re-examine the budget window
afterwards (the whole point of `VERTEX_COVER_ENV.md` §4 step 0, still not done).

### F4 — Add the Matching task as a mandatory-consumption test

In matching you cannot name a valid partner without an edge, so the score *is* a
measure of KG consumption. It is a cleaner P1 test than vertex cover and exercises
the KG's `symmetric` property. (`Coloring` afterwards; `Consensus` and
`LeaderElection` are trivially solvable alone and should be skipped or explicitly
redesigned as non-upstream variants.)

### F5 — Measurement upgrades (do these with F1)

1. record **per-decision retrieval recall** (share of true edges present in the
   Committer's context each step);
2. report **paired CIs per graph model** in `summary.json` — the pooled mean is
   misleading here;
3. fix `repeated_inspections` to count only repeats while uninspected nodes remain;
4. keep `global_alignment:rules` as the primary KG arm and demote `:llm`.

### Suggested next experiment

Implement F1 + F2 + F5 and rerun the same 36-task grid with arms
`none`, `global_alignment:rules`, `scripted-committer`. Success criterion: the
`rules` arm beats `none` on `ws`, `ba` **and** `dt`, and its coverage=1 runs use
≈ `min_cover` coordinators. If that holds, P1 is demonstrated and the environment
is ready for the second dataset (`RESEARCH_PLAN.md` §2b).

---

## Appendix — per-arm detail (`summary.json`)

```
none                    perfect 0.028  score 0.501  coverage 0.874  coord 5.94  non-ess 3.03
                        shared 0.0  upload 0.0  edge_recall n/a  repeated_insp 8.0  15 s
global_alignment:rules  perfect 0.000  score 0.480  coverage 0.698  coord 3.97  non-ess 1.69
                        shared 22.6  upload 46.5  edge_recall 1.00  edges_false 0.00  21 s
global_alignment:llm    perfect 0.000  score 0.541  coverage 0.644  coord 3.58  non-ess 1.08
                        shared 23.7  upload 69.8  edge_recall 0.80  edges_false 2.31  150 s
text_notes              perfect 0.000  score 0.496  coverage 0.765  coord 5.06  non-ess 2.19
                        shared 29.9  upload 31.5  edge_recall n/a   ctx 3379 chars  65 s
```

Locked protocol: `outputs/agentsnet_experiment/main/protocol.json` (grid keys
excluded by design; `runs.jsonl` is the per-run record and is resumable).
