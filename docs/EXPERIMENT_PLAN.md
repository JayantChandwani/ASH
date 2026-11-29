# Experiment plan

Revised 2026-11-29 for the new framing in `docs/PAPER_PLAN.md`: three research
questions, with alignment moved to a robustness analysis. This file says exactly
what is run and measured. The RQ1 build is specified in `docs/CONSISTENCY_PLAN.md`.

## Research questions

| RQ | Question |
| --- | --- |
| RQ1 Conflict handling | Does conflict handling by relation property type keep the shared store correct as the world changes, as well as LLM-decided memory updates and without a model call per fact? |
| RQ2 Retrieval | Over the same shared store, does typed retrieval lead agents to more correct beliefs than lexical, dense and untyped graph retrieval? |
| RQ3 The whole system | Does the framework give the best success and belief accuracy per character of shared context, and does each part contribute? |

Plus the robustness analysis (naming noise) and the ablation, reported with RQ3.

## Shared conventions

- **Environments and tasks.**

  | Grid | Tuning | Evaluation |
  | --- | --- | --- |
  | AgentsNet matching | ws, ba, dt; sizes 8, 16; index 3 (6 graphs) | ws, ba, dt; sizes 8, 16, 20, 30; indices 0-2 (36 graphs) |
  | AgentsNet vertex cover | as matching | as matching |
  | ALFWorld (scout, executor) | `valid_seen` games 0-19 | `valid_unseen` games 0-59 |
  | WebShop (searcher, buyer) | goals 500-519 | goals 0-99 |

- **Agents:** StateAct, temperature 0, zero-shot, 10-turn history, prompts from
  `ash/prompts/`, identical across arms. Every agent searches the shared store with
  its screen words plus its own last goal (`sharing.query_self`, on in every arm).
- **Our system's default** (where a part is not under test): LLM extractor, property
  types on, typed PPR if it passes the RQ2 gate (else lookup), the combined matcher
  once built (exact names until then), k = 8, no echo, newest-facts fallback.
- **Reimplemented baselines** follow their papers' published steps and prompts, use
  the same model and extractor as ours, and are labelled "-style".
- **Statistics:** paired by task (and by question where questions match), 95%
  bootstrap intervals over tasks (10,000 resamples). Each support criterion below is
  fixed now and applied once.
- **Determinism:** every data file is hashed; every result stores the hashes and the
  full config.

---

## RQ1 Conflict handling (scripted episodes)

Build: `docs/CONSISTENCY_PLAN.md` (round seen, scenario recorder, the five update
rules in `experiments/memory/`, `experiments/consistency_test.py`).

### What is tested

After many rounds of uploads, does the store still describe the world correctly? A
store goes wrong in three ways: **stale** (a value that is no longer true),
**contradictory** (two values for something that has one), **lost** (a true fact
deleted).

### How one episode works

1. **Scripted agents play, no LLM.** ALFWorld: the Scout visits and opens every
   receptacle; the Mover rearranges objects using the true state. AgentsNet: the
   Scout inspects nodes in a seeded order; the Committer sets answers and, at the
   high setting, revises some.
2. **Facts are extracted once and cached,** each stamped with the round it was seen.
3. **The same facts go to every update rule.** Only the rule differs.
4. **After every round, each store is scored against the truth.**

Only agents change the world, so the agent making a change always sees it. The
reference is the **reachable truth**: true facts some upload has stated so far. Every
error against it is a memory error.

### Settings (one varied at a time)

| Setting | Levels | What it stresses |
| --- | --- | --- |
| change | low (ALFWorld 2 moves; AgentsNet answers set once), high (6 moves; 2 revisions per round) | out-of-date facts |
| timing | in time; late (one agent's facts arrive 2 rounds after they were seen) | an old value arriving after a new one |
| extractor | rules (main condition), LLM (second) | update errors with and without extraction noise |

Same-round disagreements arise naturally (and on purpose with `collide=true`).

### Systems (only the update rule differs)

| System | Update rule |
| --- | --- |
| Append-only | keeps every fact |
| Untyped overwrite | same subject and relation: a fact seen later replaces one seen earlier |
| Mem0-style | for each new fact, the 10 most similar stored facts; the LLM picks ADD, UPDATE, DELETE or NONE |
| Zep-style | for each new fact, the LLM marks contradicted facts invalid from their round on |
| **Ours** | property types: newest round seen wins per slot; same round seen is a dispute; an older fact than the stored one is ignored |

### Worked example

| Round | What happens | Uploaded |
| --- | --- | --- |
| 1 | Scout sees the mug on the desk | `(mug 1, inReceptacle, desk 1)` |
| 2 | Executor picks the mug up | `(mug 1, holds, executor)` |
| 3 | Executor puts it in the fridge | `(mug 1, inReceptacle, fridge 1)` |

| Rule | Store after round 3 | Error |
| --- | --- | --- |
| Append-only | on desk; held; in fridge | stale |
| Untyped overwrite | held; in fridge (the fridge replaced the desk, but `holds` is another relation) | contradiction |
| **Ours** | in fridge (location is one slot shared by `inReceptacle` and `holds`) | correct |
| Mem0- / Zep-style | an LLM decides for each new fact | likely correct, one LLM call per fact |

### Metrics (end of every round, averaged over rounds and episodes)

Stale facts; contradictions (disputes reported separately for ours); lost facts;
store precision, recall and F1; answerability (exactly one stored value, and the true
one, read straight from the store); model calls and tokens per upload.

### Scale

ALFWorld 60 evaluation episodes, AgentsNet matching and vertex cover 36 each, per
setting. WebShop is not used: nothing in it changes.

### Support criterion

At the high change setting and with late reports, ours has store F1 at least 0.05
above both append-only and untyped overwrite, and no more than 0.02 below the better
of Mem0-style and Zep-style, with no model calls.

---

## RQ2 Retrieval (live)

### Setup

Our store (LLM extractor, property types), live agents. Only the retriever differs.
Every retriever: the same store, k = 8, no echo, newest-facts fallback, the same
search terms (screen words plus the agent's own goal).

| Retriever | Ranking |
| --- | --- |
| Lookup (lexical) | facts sharing words with the terms; more matches first |
| BM25 (lexical) | BM25 over facts written as text lines |
| Dense | cosine between the embedded terms and each embedded fact line |
| Untyped PPR (HippoRAG-style) | personalised PageRank over all facts, relation ignored |
| **Typed PPR** | the walk uses only schema entities; seeds from entity names and, at half weight, from matching values; mass divided by degree |

### Runs

- Grids: matching, vertex cover, ALFWorld (evaluation tasks); WebShop success only
  (no probes).
- **Probe runs**, separate from success runs: a probe every 3 decisions, in
  `decision` mode (the agent answers only from what it read that turn and its
  history).
- **Pilot first:** ALFWorld tuning tasks, typed PPR, lookup, BM25 and dense.

### Metrics

- **Primary:** correct rate on seen questions.
- Wrong and missed rates on seen questions; made-up rate on unseen questions.
- **Answer in context:** the share of seen questions whose answering fact was in the
  decision context (separates retrieval misses from reasoning errors).
- Success; characters of shared knowledge per decision (reported, not fixed).

### Support criterion

Pooled over the three probe grids, typed PPR's seen-correct rate is at least 5
points above every baseline, with the paired interval against each above 0, and
success is not lower than lookup's by more than 0.02.

---

## RQ3 The whole system (live)

### Frontier

| Arm | Shares | Retrieval |
| --- | --- | --- |
| none | nothing | — |
| solo | one agent sees and does everything | — |
| LLM notes | free-text notes | BM25 |
| StandardRAG | raw environment text | dense |
| HippoRAG | raw environment text | graph RAG |
| Mem0-style memory | LLM-extracted facts, Mem0-style updates | dense |
| Zep-style memory | LLM-extracted facts, Zep-style invalidation | dense + BM25 |
| **Ours** | typed facts, property types, alignment | typed retrieval (per RQ2) |

- Every sharing arm's retrieved knowledge is cut, in rank order, to a budget of
  **250, 500, 1,000 and 2,000 characters**. One item means different amounts in
  different arms (a triple, a 60-character note, a whole raw observation), so a
  common character budget is the fair control.
- All four grids, evaluation tasks. Success runs everywhere; probe runs (`question`
  mode) on the three probe grids.
- Plot success and seen-correct rate against characters of shared knowledge, with
  whole-prompt tokens per decision alongside.

### Ablation (live, 1,000 characters, all four grids)

| Variant | Conflict handling | Retrieval |
| --- | --- | --- |
| full | property types | typed |
| without property types | append-only | typed |
| without typed retrieval | property types | lookup |

### Robustness to naming noise (offline, `experiments/alignment_test.py`)

- **Data:** each agent's own facts from the rules-extractor runs
  (`data/alignment/`, hashed). ALFWorld, matching, vertex cover. WebShop joins once
  searcher and buyer runs exist and are exported.
- **Noise,** each agent with its own habits, added one level at a time: N0 none, N1
  format, N2 joined or split words, N3 paraphrases (a reviewed list, ALFWorld only),
  N4 typos. Also paraphrase-only and typo-only. Instance numbers are never changed.
  Paraphrase is labelled as a stress test for settings without grounding; our
  environments do not produce it.
- **Methods:** exact; normaliser; fuzzy; embedding; **the combined matcher (ours)**,
  each with the number guard; plus the combined matcher **without** the guard.
- **Measures:** B-cubed P/R/F1, cross-agent recall, wrong merges (same-type
  instances separately), embedding calls.
- **Results so far** (`scripts/outputs/alignment_test/REPORT.md`): exact names give
  0.00 cross-agent recall from N1 on; normaliser and fuzzy solve N1-N2; embedding
  wins on paraphrase (0.88 vs. 0.78), fuzzy on typos (0.96 vs. 0.77); mxbai and
  nomic nearly the same (mxbai slightly better on ALFWorld). 5 wrong merges in
  ALFWorld, still to inspect.
- **Expected for the combined matcher:** the best of both at every level, and no
  wrong merges with the guard. Stated as a robustness property, not a research
  question.

### Support criterion

On at least three of the four grids, ours has the highest success at two or more
budgets and is never below the best baseline by more than 0.02 at any budget; in the
ablation, removing each part lowers success or seen-correct rate on at least two
grids.

---

## Run counts (live runs only; scripted episodes cost little)

232 evaluation tasks per arm per condition (36 + 36 + 60 + 100); probe grids 132.

| Block | Arms × conditions | Success runs | Probe runs |
| --- | --- | --- | --- |
| RQ2 | 5 retrievers | 1,160 | 660 |
| RQ3 frontier | 6 sharing arms × 4 budgets, plus none and solo once | 6,032 | 3,168 |
| RQ3 ablation | 3 variants | 696 | 396 |
| **Main model total** | | **7,888** | **4,224** |

At the first grid's pace (about 750 runs a day) that is about **16 days** on one GPU.
The other two models run only the frontier at 1,000 characters (about 1,860 success
runs each). Cheapest cuts if needed: probes at two budgets only; drop the 250 budget;
drop HippoRAG.

## Models and machines

| Role | Model | Why |
| --- | --- | --- |
| main | Qwen2.5-7B-Instruct | every experiment so far |
| other family, same size | Llama-3.1-8B-Instruct | rules out a Qwen-specific effect |
| same family, larger | Qwen2.5-32B-Instruct | shows whether the gains hold with a stronger model |

- **One model, one backend, one machine;** never split the arms of one comparison
  across machines.
- GPU server (vLLM): the main model, everything. Mac Studio: the other two models
  (the RQ3 frontier at one budget), after checking JSON-schema output and throughput
  there.

## Open decisions

1. Compute cuts, if needed (above).
2. Mac serving stack (which one supports JSON-schema output reliably).
3. A closed API model on a subset, or not.
