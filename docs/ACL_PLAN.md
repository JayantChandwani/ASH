# ACL plan — 13 days

Deadline: January (ARR).

Milestones are **not** a results freeze. They are:

- **10 Nov — story lock.** The interaction either exists or it does not. Everything after depends on this.
- **15 Nov — draftable.** Enough results to write a full paper with placeholders in named slots.
- **Dec — fill the slots.** Remaining runs execute while writing.

---

## 1. The claim

> **Representation choice interacts with how structured the observations are.**
> Retrieval over raw text is sufficient when observations arrive as records. Typed facts pay only
> when the agent must extract structure from prose — and the size of that gain tracks how much the
> extractor has to infer.

Falsifiable, and it is about representation and extraction loss (a language question). It turns the
current two-dataset accident into a manipulated variable.

**Second claim, and the one that survives a strengthened baseline:**

> **Typed exchange reaches a statistically equivalent task outcome at a fraction of the cost.**

Accuracy is not where this paper wins. Fixing the baseline privileges will make RAG look better, not
worse. So the primary claim is **non-inferiority at lower cost**, tested properly (section 4b), with
the mechanism analysis as the explanation for *when* that trade holds.

**Not claimed:** privacy, adversarial robustness, federation, multi-hop, cross-environment transfer.

---

## 2. Identification

Current evidence is confounded three ways, and no amount of extra ablation fixes any of them:

1. **The two arms do not see the same input.** `Extractor._prompt` gives the KG arm a 4-step window,
   the relation schema, and its own current facts. `RAGBaselineSharing` gives the RAG arm **one
   observation**, JSON-dumped, no schema, no state. The KG arm is handed the answer format.
2. **The RAG baseline is handicapped on ALFWorld** by HippoRAG's own OpenIE (dropped passages), so the
   0.667 vs 0.333 win is attributable to the baseline's weakness.
3. **The cost metric counts JSON floats**, inflating bytes ~5x on the embedding side; the downlink is
   99.8% a broadcast the pipeline never reads.

The fixing design: **one task family, one renderer, levels of observation structure, both arms fed
identical text at an identical context budget.** Then structure is the only thing that varies.

| level | what the agent sees |
| --- | --- |
| `structured` | the observation record, fields rendered plainly |
| `template` | terse sentences, one clause per fact |
| `prose` | verbose natural language, same facts, with distractor clauses |

The facts are identical at every level. That is the strength of the design and must be said aloud.

---

## 3. Framework changes, in order

**F1 — equalise the inputs. Blocker; nothing is defensible before this.**
One renderer feeds both arms: same window, same text, same schema where the flash permits. RAG
indexes exactly the text the extractor reads.

**F2 — honest cost metric.** Count a tensor as `numel() * 4` bytes; report context in **tokens**;
log LLM calls and tokens per run.

**F3 — structure knob.** `observation_style: structured | template | prose` in config, applied in the
renderer. This is the experimental variable, so it must be one config line.

**F4 — mechanism telemetry.** Per decision, log whether the returned context contained the fact the
agent needed: exact triple match for the KG arm, string match for the RAG arm.

**F5 — matched context budget.** Cap chars/tokens per decision identically for all arms.

**F6 — drop the retraction wire field** (optional cleanup; not needed for the paper).

---

## 4. Runs, in two phases

### Phase 1 — the critical path (ends of the axis only)

```text
2 styles (structured, prose) x 2 arms (RAG, KG-llm) x 12 tasks x 2 seeds = 96 runs
```

Measured: KG-llm ~5 min/run at 40 rounds, RAG ~10 min. About **12 machine hours**.

Two points are enough to see an interaction. If it is not visible between the extremes, the middle
point will not rescue it — so run the ends first and learn the answer a week earlier.

### Phase 2 — while writing (parallel, not blocking)

```text
template middle point   1 style x 2 arms x 12 tasks x 2 seeds = 48 runs, ~6 h
ALFWorld anchor         2 splits x 2 arms x 10 games x 1 seed = 40 runs, ~2 h
extra seed on Phase 1   +96 runs, ~12 h
rules oracle / solo     cheap diagnostics
```

None of Phase 2 can change the story. All of it improves the paper.

---

### Efficiency experiments (same runs, different metrics)

Efficiency is measured from the Phase 1 runs, not from a separate grid. Five measures, in priority
order:

**E1 — cost against rounds, at matched accuracy. This figure carries the paper.**
Plot context tokens per decision and bytes per round against round number (1..40), both arms. The
claim is a *divergence*: fact context stays bounded because `k` is fixed and facts are compact,
while text context grows with the corpus. A single-number comparison cannot show this; a curve can.

**E2 — cost decomposition.** Where the bytes go: facts, embeddings, broadcast. This is where the
metric gets fixed (float32, not JSON decimals) and where the 48.6 kB/round prototype broadcast stops
dominating a result it has nothing to do with.

**E3 — extraction bill.** LLM calls and tokens spent by each arm to acquire the same knowledge. The KG
arm pays an extractor call per step; HippoRAG pays OpenIE per chunk plus a retriever call. Report it
honestly — it is the KG's real cost and hiding it is how efficiency sections get discredited.

**E4 — wall-clock per round.** Already striking on ALFWorld (12 s vs 182 s). Report with variance.

**E5 — latency and cost against agent count** (N = 2, 4, 8) if the environment allows. Optional, but
it is the only experiment that speaks to the federated framing.

### Two budget conditions, both required

- **free budget** — each arm spends what it likes. This is where the equivalence claim is measured.
- **matched budget** — both arms truncated to the same context tokens. This exists to prove the KG is
  not tying by *starving* its agent of context. Without it, a reviewer will say the equivalence is an
  artefact of feeding the agent less.

### The statistic that makes "no worse" publishable

Do **not** read overlapping intervals as equivalence. Pre-specify a margin (5 points of score), run a
paired **TOST** over tasks, and report the interval against the margin. "CI includes zero" is a
failure to detect a difference; TOST is a claim of no meaningful difference. Reviewers reject the
first and accept the second.

## 5. What unlocks writing, when

The mistake is treating writing as something that waits for results. Most of the paper does not.

| can be written now | needs the story lock (10 Nov) | needs Phase 2 |
| --- | --- | --- |
| intro, motivation, problem setup | results section | middle-point curve |
| the design and its justification | interaction figure | anchor table |
| related work | mechanism section | error analysis |
| framework description | abstract's direction | per-task dots, seed spread |

Practical order: write the setup and the design first, because F1-F5 are settled the moment you
implement them, and writing them exposes design holes while you can still fix them.

---

## 6. Decision rules, fixed before running

- **Primary:** difference-in-differences on the two extremes. For each task, `KG - RAG` at
  `structured` and at `prose`; test whether that difference changes. Paired over tasks, bootstrap CI.
- **Confirm:** the interaction CI excludes zero and points the hypothesised direction.
- **Mechanism:** KG extraction recall rises and RAG retrieval recall falls as structure decreases; the
  gain correlates with the gap between them.
- **Not confirm:** overlapping intervals, or the interaction reverses.

Write these down now and do not move them after seeing results.

## 7. Kill criteria

If no interaction is visible between the extremes by **10 Nov**, the primary claim dies. Fallback:

> "Retrieval over raw text is a strong baseline for agent knowledge sharing; typed facts do not beat
> it reliably at matched budget."

Weaker ACL paper, still honest. Decide **before** starting whether you would write it. If not, the
risk is the full 13 days.

## 8. Timeline

| dates | work |
| --- | --- |
| 3-4 Nov | F1 input equalisation |
| 5 Nov | F2 cost metric, F3 structure knob |
| 6 Nov | F4, F5 + pilot (1 style, 3 tasks, measure real per-run cost) |
| 7-9 Nov | Phase 1 grid (96 runs) |
| **10 Nov** | **story lock: run the interaction test, decide direction** |
| 11-14 Nov | write setup/design/related work; launch Phase 2 in background |
| 15 Nov | draftable: full paper with named placeholders |
| 16-30 Nov | fill placeholders as Phase 2 lands |
| Dec | polish, error analysis, extra seeds |

Slip rule: if the 6 Nov pilot shows a run above 12 minutes, cut tasks 12 -> 8 the same day and keep
the two-extreme design. Never cut the extremes.

## 9. What is cut

- privacy -> one paragraph of limitations, not a contribution
- adversarial robustness -> out of this paper entirely
- `text_notes`, `rules` as a headline arm, multi-hop, cross-graph transfer
- ALFWorld as an axis (it stays as the anchor)

## 10. Known limits to state ourselves

- Two seeds on the main grid is thin; show per-task dots rather than hiding it.
- The extractor is a 7B model; scale is untested.
- The "structure" axis is a rendering choice, not a change of task difficulty — the facts are
  identical at every level.

---

## 11. The multi-agent environment

ALFWorld's engine is single-player: every command is relative to one player, and
`admissible_commands` is computed for that player alone. We simulate N bodies over it rather than
fork TextWorld, because the single-player assumption lives in the engine's backend and forking it is
not a 13-day job.

**Mechanism.** Each agent has a position (a location id). Before an agent observes or acts, the engine
is synchronised to that agent's position with an internal `go to`, then the agent's own command is
issued. Positions change only through an agent's own `go to`. The engine's view after a sync is that
agent's private observation, rendered by TextWorld itself, so every agent sees the same text style
and no role gets a privileged format.

**What is true.** The world is genuinely shared: object state, container contents and task progress
all live in one game. Positions are independent, so agents have private views and the Scout can know
things the Executor does not.

**What is not true.** Simultaneity. Agents act one at a time with the engine synchronised between
them. State this in the paper rather than implying a real-time multi-agent world.

**Step clock.** Syncs consume engine steps, which would inflate the episode limit. `Limit.nb_steps`
is decremented after every sync, so the clock advances only on real agent actions. Verified: 12
alternating observes produce a counter delta of zero.

**Sync failure is loud.** A sync raises if the target position has no reachable receptacle, or if the
engine does not land on the intended location. A silent fallback would let one agent read another
agent's room, which is the exact confound this work exists to remove.

**Known artefacts.** The initial observation has no addressable receptacle, so every agent is placed
at one at reset. Synced views read "You are at X"; an agent's own move reads "You arrive at X".
