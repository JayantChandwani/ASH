# Implementation Plan

This plan covers the main experiments (E1 to E4) from `~/QMUL/paper/paper.tex`.
Ablations are left out on purpose and will be planned later.

## How to use this plan

- Do the phases in order.
- Each phase ends with a **check**. Do not start the next phase until the check passes.
- Inside a phase, make one small change at a time, run it, and confirm it works.
- No commits without approval.

## Overview

| Phase | What | Outcome |
| --- | --- | --- |
| 0 | Clean start | Old results saved, clean repo |
| 1 | Fix AgentsNet bugs | Correct environment and a working fact store |
| 2 | One shared harness for every arm | Same loop and same accounting everywhere |
| 3 | Baselines | Server RAG and server graph RAG working |
| 4 | AgentsNet main run (Gate 1) | First real E1 result |
| 5 | 2WikiMultiHopQA environment | Second environment, E1 result |
| 6 | ALFWorld environment | Third environment, E1 result |
| 7 | E2: scale | Does the byte gap grow with world size? |
| 8 | E3: noisy extraction | Does the store stay clean? |
| 9 | E4: leakage | Does the format limit what leaks? |
| 10 | Figures and tables | Paper-ready results |

---

## Phase 0: Clean start

1. Commit the pending docs (with approval).
2. Copy the old result files (`~/QMUL/plot_data`) into an archive folder, so new runs never mix with old ones.

**Check:** `git status` is clean and the old results are archived.

---

## Phase 1: Fix AgentsNet bugs

One fix at a time, in this order.

1. **Context length.** Set the model context size explicitly (Ollama silently cuts prompts at about 2,000 tokens). Log prompt tokens for every call and warn when a prompt nears the limit.
   - Check: a long test prompt with a marker word at the start still returns the marker.
2. **Enforce the score rule inside the environment.** Only the Scout may see the score. Remove it from anything a Scout can share, once, at the environment level, so no arm can pass it on by accident.
   - Check: the LLM-free probe finds no score in the Committer's context, in any arm.
3. **No item-count limits.** Retrieval must not be limited by number of items (8 single edges is not the same as 8 whole notes). Log the size of the retrieved context for every call.
   - Check: the probe shows the context size logged per call, in characters and tokens.
4. **Fix our own retrieval (bug in our method).** The `Yes` answer node crowds edges out of PPR. Replace it with simple lookup: exact entity names, no embedding alignment, no PPR. Return facts about the nodes being asked about, and skip facts the agent can already see. Put it behind a config switch.
   - Check: on a 30-node graph the probe returns every edge of the queried nodes, and download bytes drop sharply.

**Phase check:** rerun the LLM-free probe; all four fixes hold together.

---

## Phase 2: One shared harness

1. **One arm interface.** Every arm offers the same two operations: `upload(client, content)` and `query(client, question, budget)`, which returns text. Move the existing arms behind it.
2. **Accounting.** Record per client per round: upload bytes, download bytes, LLM calls and tokens. Also record LLM calls made on the server.
3. **Full-information arm (the ceiling).** One agent gets every client's observations with no budget limit.

**Check:** run every arm on one small AgentsNet task. The accounting table prints and makes sense (for example, no sharing shows 0 bytes).

---

## Phase 3: Baselines

1. **Server RAG.** Build it from the existing `text_notes` code, which already uploads text and searches with BM25. Upgrade the search to BM25 plus embeddings, then a reranker picks the best passages within the context budget. `text_notes` stops being a separate arm.
2. **Server graph RAG.** Wrap HippoRAG 2 behind the arm interface. It must accept new uploads every round. If it cannot, use LightRAG instead.
3. **Sanity check.** Run HippoRAG 2 the normal way (one central corpus) on a small 2WikiMultiHopQA sample and compare with its published numbers.

**Check:** both baselines run on a small AgentsNet task, and the HippoRAG 2 sanity numbers are close to the paper's.

---

## Phase 4: AgentsNet main run (Gate 1)

1. Grid: 3 graph families, sizes 8 and 16, 3 seeds, all arms.
2. **Budget curve:** run every arm at several context sizes (500, 1k, 2k, 4k characters, and unlimited).
3. Produce the E1 figures: success vs total bytes, and success vs context size.

**Gate 1:** our fact store matches the best baseline's success with far fewer bytes, and reaches it at a smaller context size. If not, stop and find out why before adding environments.

---

## Phase 5: 2WikiMultiHopQA (documents split across clients)

1. Load the dataset and pick a fixed sample of questions.
2. **Split:** put each question's supporting documents on different clients, so no client can answer alone. Spread the distractor documents across clients.
3. **Roles:** reader clients (each searches only its own documents) and one answerer.
4. **Relation set:** taken from the Wikidata relations the dataset uses. Extraction is LLM-only here, since rules cannot read free text.
5. **Scoring:** exact match and F1 for answers. Fact precision and recall against the gold evidence triples.

**Check:** the full-information arm scores well and the no-sharing arm scores low. This proves sharing is needed.

Then run E1 on this environment, including the budget curve.

---

## Phase 6: ALFWorld

1. Install ALFWorld and run one scripted episode with a single agent.
2. **Split the actions:** the Scout moves and looks; the Executor handles objects. Decide which side opens containers.
3. **Rules extractor:** ALFWorld text follows fixed templates, so rules can read it. Ground truth comes from the environment's own state.
4. **Scoring:** task success rate.

**Check:** a scripted Scout and Executor with perfect sharing solve tasks; without sharing they often fail.

Then run E1 on this environment, including the budget curve.

---

## Phase 7: E2, scale

Grow each world and watch the byte gap:

- AgentsNet: graph sizes 8, 16, 30.
- ALFWorld: tasks grouped by number of rooms and objects.
- 2WikiMultiHopQA: more clients and more distractor documents.

**Check:** one figure per environment, success and bytes against world size.

---

## Phase 8: E3, noisy extraction

1. Build a noise injector applied to what each client uploads: wrong relation, wrong entity, invented fact.
2. Apply the same kinds of noise to the baselines' uploaded text, so the test is fair. The exact text-noise rules need deciding first.
3. Noise rates: 0, 10, 30 percent.

**Check:** figure of fact precision, recall and success against noise rate, for every arm.

---

## Phase 9: E4, leakage

The attack choice is still open (see the reading list).

1. Plant secrets in client observations: some the schema rejects, some phrased as allowed facts.
2. An attacker client sends extraction queries to the shared store.
3. Measure the share of secrets recovered per arm, and how much private text reaches the server.

**Check:** recovery-rate table per arm, both secret types reported.

---

## Phase 10: Figures and tables

1. One script that rebuilds every figure from the saved result files.
2. Main table: success, bytes up and down, LLM calls, per arm and environment.

**Check:** every number in the paper can be regenerated from a single command.
