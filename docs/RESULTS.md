# Results so far

Last updated 2026-11-17. Two runs on the same small task sets: the "repeat" run of
2026-11-13 (task success and cost) and the thesis run of 2026-11-17 (task success,
cost and belief probes). Both are preliminary: 12 tasks per grid (50 for WebShop),
one run per task, and runs are not exactly repeatable even at temperature 0 (two
identical vLLM runs diverged by step 7 and scored 0.0 and 0.375).

## Common setup

- Model: Qwen2.5-7B-Instruct on vLLM, temperature 0, for agents and extractor.
- Task sets:
  - AgentsNet matching: 12 graphs (families ws, ba, dt; 8 nodes; indices 0-3);
    40 rounds x 1 step.
  - ALFWorld seen (`valid_seen`) and unseen (`valid_unseen`): games 0-11;
    12 rounds x 3 steps.
  - WebShop (repeat run only): 50 goals.
- Arms: `none` (no sharing), `solo` (one agent with every action), `text_notes`
  (environment text, BM25; since renamed `text_notes:raw`, as `text_notes` now means
  LLM-written notes), `rag_baseline:standard` (StandardRAG),
  `rag_baseline:hipporag` (HippoRAG), `global_alignment:rules` (ours, rules
  extractor) and `global_alignment:llm` (ours, LLM extractor).
- Intervals: 95% bootstrap over tasks, paired by task.

## Run 1: repeat run (2026-11-13)

Source: `~/QMUL/figures/repeat_*.png` and `repeat_summary.csv`. The raw output folders
were not copied to the laptop, so the exact settings are not verified. The flat and
zig-zag score curves fit temperature 0. This run had no belief probes.

### Task success

| Arm | Matching | ALFWorld seen | ALFWorld unseen | WebShop |
| --- | --- | --- | --- | --- |
| none | 0.29 | 0.08 | 0.17 | 0.03 |
| solo | **0.60** | **0.50** | **0.42** | 0.02 |
| text_notes | 0.31 | 0.25 | 0.17 | 0.00 |
| StandardRAG | 0.36 | 0.25 | 0.17 | 0.04 |
| HippoRAG | 0.40 | 0.25 | 0.17 | 0.00 |
| ours, rules | 0.31 | 0.25 | 0.17 | 0.04 |
| ours, LLM | **0.41** | **0.33** | 0.17 | 0.02 |

Paired difference from `none`:
- **Matching:** solo +0.31 (the only interval above zero). Text +0.02, StandardRAG
  +0.07, HippoRAG +0.10, ours rules +0.02, ours LLM +0.11.
- **ALFWorld seen:** solo +0.42; text, both RAGs and ours rules +0.17; ours LLM +0.25.
  Most intervals touch zero.
- **ALFWorld unseen:** solo +0.25; every sharing arm +0.00.

### Cost (matching)

Context read per decision: ours 166 (LLM) and 214 (rules) characters, against about
940 for text notes and both RAGs. Download per run: 13-17 kB against about 73 kB.

### Notes

- Sharing no longer scored below no sharing on matching, which it did before the
  no-echo and dispute fixes.
- In matching, every arm's score was flat or zig-zagged from about round 16 on:
  greedy decoding repeats or alternates the same choice.
- **WebShop was broken in every arm** (0.00 to 0.04, solo included): a setup bug, not
  a result. Still unresolved.

## Run 2: thesis run with belief probes (2026-11-17)

Source: `~/QMUL/outputs/thesis/{matching,alfworld_seen,alfworld_unseen}` (84 runs each,
no errors) and `probe_report/`. Commit `feb32fc`, launched with
`scripts/run_thesis.sh`.

Settings: StateAct agents, 10-turn history (solo 30). Extractor: newest step only,
grounding on, example forms on, no task prompt. Probes every 3 decisions, fact logs on.
WebShop was not run.

### Task success (RQ1)

| Arm | Matching | ALFWorld seen | ALFWorld unseen |
| --- | --- | --- | --- |
| none | 0.40 | 0.33 | 0.17 |
| solo | 0.40 | **0.42** | 0.25 |
| text_notes | 0.42 | 0.17 | **0.33** |
| StandardRAG | **0.45** | 0.17 | 0.17 |
| HippoRAG | 0.41 | 0.25 | 0.17 |
| ours, rules | 0.33 | 0.25 | **0.33** |
| ours, LLM | 0.39 | 0.33 | 0.17 |

Paired differences, with 95% intervals:

| Arm | Matching vs none | ALFWorld seen vs StandardRAG | ALFWorld unseen vs none |
| --- | --- | --- | --- |
| text_notes | +0.02 [-0.15, +0.22] | +0.00 [-0.33, +0.33] | +0.17 [+0.00, +0.42] |
| StandardRAG | +0.05 [-0.15, +0.26] | | +0.00 [-0.25, +0.25] |
| HippoRAG | +0.01 [-0.20, +0.23] | +0.08 [+0.00, +0.25] | +0.00 [-0.25, +0.25] |
| ours, rules | -0.06 [-0.26, +0.14] | +0.08 [+0.00, +0.25] | +0.17 [+0.00, +0.42] |
| ours, LLM | -0.01 [-0.18, +0.17] | +0.17 [+0.00, +0.42] | +0.00 [-0.25, +0.25] |

No arm is separable from another on task success with 12 tasks.

### Cost (RQ1)

| Arm | Context per decision (chars): matching / seen / unseen | Download kB per run: matching / seen / unseen |
| --- | --- | --- |
| text_notes | 960 / 396 / 311 | 76.8 / 26.9 / 18.5 |
| StandardRAG | 894 / 484 / 459 | 71.5 / 31.9 / 30.8 |
| HippoRAG | 869 / 461 / 436 | 69.5 / 29.5 / 29.7 |
| ours, rules | 216 / 120 / 117 | 17.3 / 7.3 / 7.2 |
| ours, LLM | 172 / 117 / 107 | 13.7 / 6.6 / 7.4 |

Our arms read about **4-5x less context** and download **about 4-5x fewer bytes** in
every grid. The LLM extractor is slower: 537 s per matching run against 73-117 s for
the others. No agent turns were trimmed in any run (`trimmed_turns` 0).

### Whole prompt (added 2026-11-18)

The table above counts only the shared-knowledge block. Rebuilt from the trajectories
(system prompt, 10-turn history, current turn; characters per decision; the past
replies' short "goal" line approximated by the task goal):

| Arm | Matching | ALFWorld seen | ALFWorld unseen |
| --- | --- | --- | --- |
| none | 5.7k | 10.8k | 10.7k |
| solo | 17.7k | 33.2k | 30.3k |
| text_notes (raw) | 15.3k | 15.2k | 13.5k |
| StandardRAG | 14.7k | 16.2k | 15.6k |
| HippoRAG | 14.4k | 15.9k | 15.5k |
| ours, rules | 8.5k | 13.0k | 12.1k |
| ours, LLM | **7.8k** | **12.6k** | **12.3k** |

- History dominates: each past turn keeps the knowledge read at that turn, so shared
  text is paid for again for every turn it stays in the history window.
- Against StandardRAG, the whole prompt is **1.9x** larger on matching and **1.3x**
  on ALFWorld. The 4-5x figure holds only for the shared block.
- In ALFWorld, the current view (with the list of valid commands) is most of each
  turn, whatever the arm.
- From now on, runs record the exact whole prompt per decision: `prompt_chars_mean`,
  `prompt_tokens_mean` and `prompt_tokens_total` in `runs.jsonl`.

### Belief probes (RQ3)

Design: every 3 decisions, before acting, an agent answers one question generated from
the true state:
- AgentsNet: "Are X and Y neighbours?" (yes / no / unknown);
- ALFWorld: `"Where is <object>?"` (a location / carried / unknown).

The question rule, the same in every arm:
- slot one: a seen pair that are neighbours (ALFWorld: a seen object);
- slot two: a seen pair that are not (ALFWorld: a seen object);
- slot three: an unseen pair (ALFWorld: an unseen object).

"Seen" means the agent observed it itself, or the team observed it before the last
upload. Knowledge is retrieved for the question's names and shown in its own block,
with the instruction to answer only from it, or else answer unknown. The probe never
enters the agent's history. `none` and `solo` are not probed.

Roles counted: the Committer in matching (the Scout sees edges itself); both roles in
ALFWorld.

**Matching, Committer** (168 probes per arm):

| Arm | Seen "yes": right | Seen "no": right | Seen: wrong | Seen: missed | Unseen: unknown | Unseen: made up |
| --- | --- | --- | --- | --- | --- | --- |
| text_notes | 75/84 (89%) | 9/60 (15%) | 13% | 28% | 96% | 4% |
| StandardRAG | 77/84 (92%) | 12/60 (20%) | 14% | 24% | 92% | 8% |
| HippoRAG | 72/80 (90%) | 18/60 (30%) | 16% | 20% | 96% | 4% |
| ours, rules | **83/84 (99%)** | 7/60 (12%) | 22% | 16% | 62% | **38%** |
| ours, LLM | 59/84 (70%) | 12/60 (20%) | 15% | 35% | 92% | 8% |

**ALFWorld, both roles** (seen / unseen grid):

| Arm | Seen: right | Seen: wrong | Seen: missed | Unseen: unknown |
| --- | --- | --- | --- | --- |
| text_notes | 78% / 73% | 8% / 17% | 14% / 10% | 97% / 89% |
| StandardRAG | 78% / 75% | 11% / 14% | 12% / 11% | 89% / 81% |
| HippoRAG | 78% / 78% | 14% / 12% | 9% / 10% | 95% / 80% |
| ours, rules | 78% / 76% | **4% / 9%** | 18% / 15% | 94% / 82% |
| ours, LLM | 67% / 69% | **6% / 7%** | 27% / 25% | 91% / 86% |

**Right answers when the evidence was in the retrieved context** (seen questions;
matching / ALFWorld seen / ALFWorld unseen):

| Arm | Right with evidence |
| --- | --- |
| text_notes | 81/134 (60%) / 103/105 (98%) / 88/106 (83%) |
| StandardRAG | 86/135 (64%) / 98/110 (89%) / 97/112 (87%) |
| HippoRAG | 83/130 (64%) / 89/98 (91%) / 111/122 (91%) |
| ours, rules | **83/84 (99%)** / **92/92 (100%)** / **93/99 (94%)** |
| ours, LLM | **50/50 (100%)** / **64/65 (98%)** / **82/85 (96%)** |

"Evidence" means one retrieved line names both the object and its true location
(ALFWorld), or both nodes (matching). The matching version is generous to text, where
a neighbour list can name both nodes without saying they are connected.

### What the probes show

1. **When our store delivers a fact, the agent believes it correctly almost every
   time** (94-100%), against 60-98% when it reads text or RAG passages.
2. **In ALFWorld, our arms hold the fewest false beliefs** about seen objects (4-9%
   wrong, against 8-17%).
3. **Our LLM arm answers "unknown" more often** on seen questions (25-35% missed),
   because of extraction gaps: it knows less, but what it believes is more often true.
4. **Weakness: in matching, the rules arm made up an answer for 38% of unseen pairs**
   (4-8% elsewhere). Shown exact facts about nearby edges, the Committer guesses that
   unseen pairs are connected.
5. **"No" questions are hard for every arm** (12-30% right). The 7B model reasons
   poorly about absence; the triple format also does not say that a neighbour list
   is complete.

## Open issues

- **RQ4 not done.** Needs the arm with property types off (`plain_relations=true`) on
  the same grids, plus a scorer for stale and contradictory facts. For ALFWorld this
  means replaying each game's actions to rebuild the true state per round.
- **Solo on matching** dropped from 0.60 (repeat run) to 0.40 (thesis run). Cause
  unknown.
- **WebShop** still broken; excluded from the thesis run.
- **Small samples:** 12 tasks per grid and one run per task. The planned paper grid is
  AgentsNet vertex cover and matching at sizes 8, 16, 20 and 30 (72 graphs), and
  about 100 ALFWorld games.
- **Not repeatable:** single-task differences between runs are noise. Repeating each
  task 2-3 times would add information.
