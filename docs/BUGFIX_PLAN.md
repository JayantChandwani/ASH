# Bug-fix plan: echo and dispute

Date: 2026-11-11. Base commit: `00293ea`. Status: planned, nothing changed yet.

## Why

The overnight AgentsNet matching run (`~/QMUL/outputs/agentsnet_matching/`) showed four
sharing arms (text notes, StandardRAG, HippoRAG, ours with the LLM extractor) stalling
at about 0.35, below no sharing (0.54). The trajectories point to two bugs.

| Bug | Evidence | Arms |
| --- | --- | --- |
| **Echo**: agents retrieve their own uploads | In the second half of matching games, 38-76% of the 8 retrieved items are the Committer's own answers, which it already sees. Only 2-4 items carry edges. ALFWorld text notes: about 53%. | Every sharing arm |
| **Dispute**: true neighbour lists shown as conflicts | `(Cheryl, CONNECTED_TO, Ashley \| Judy \| Samantha \| Tyler \| Zachary) disputed` for a node's real neighbours | Ours only |

## Fix 1: no echo (every arm, one rule)

**Rule:** an agent never retrieves knowledge that only it contributed. Its own observations
are already in its history. A fact or note that another agent also contributed is still
returned.

1. `ash/sharing.py`: the `Sharing` protocol and `NoSharing` change to
   `recall(self, role: str, terms, k)`.
2. `ash/agentsnet/runner.py` (line 80): pass the role,
   `sharing.recall(role, observation["terms"], retrieve_k)`.
3. `ash/global_alignment/sharing.py`: drop facts whose support (`server.facts[key]`, a
   map of source to round) contains only this role. Filter **before** taking the top k,
   so the agent still gets k items from others.
4. `ash/text_notes/sharing.py`: drop notes whose `source` is this role, before the top k.
   `BM25Retriever.retrieve` needs a way to skip them (an `exclude_source` argument or a
   filtered store).
5. `ash/rag_baseline/sharing.py` and `server.py`: the engine returns document text only.
   Keep a map from text to the set of sources that uploaded it (the server already
   dedupes on `(source, text)`), ask the engine for more than k (for example 3k), drop
   texts uploaded only by this role, keep the first k.
6. Update every self-test that calls `recall(terms, k)`.

**Tests:**
- Per arm, a self-test where the Scout uploads A and the Committer uploads B:
  the Committer's recall contains A and not B.
- A fact both agents uploaded is still returned to each.
- With more than k foreign items, exactly k come back.

## Fix 2: disputes only for single-valued relations (ours)

`ash/global_alignment/server.py`, `disputed()` (line 133) and `_track_disputes()`:
a slot with several values counts as a dispute only if its relation is single-valued
or in a shared slot (`conflict_group` is non-empty). Many-valued relations such as
`CONNECTED_TO` never do.

**Tests:**
- Three `CONNECTED_TO` facts for one node: `disputed()` is empty, `round_stats["disputes"] == 0`.
- Two same-round `HAS_STATE` values: still disputed, as today.
- `recall` prints a neighbour list as separate facts, without "disputed".

## Fix 3: cap solo's history (small, same pass)

Two ALFWorld solo runs crashed: the full history passed the 32k-token context
(`~/QMUL/outputs/alfworld_seen/errors.jsonl`). Set `agent.solo_history_turns` default to
a bounded window (30 turns) instead of `-1`. Report solo as "single agent", not a
ceiling.

## Validation

1. All self-tests pass (`python -m` on every module with a `demo()`).
2. Local smoke on this laptop (Ollama, `qwen2.5:7b`): AgentsNet matching, size 16,
   tuning graph index 3, every arm, 1 seed, short budget. Check:
   - the share of the Committer's retrieved items that are its own answers is 0;
   - no `CONNECTED_TO ... disputed` lines in our arm's knowledge;
   - nothing in `errors.jsonl`.
3. No commit until reviewed.

## After the fixes (not part of this pass)

1. Server rerun of matching at size 16 on tuning graphs, to check the stall is gone.
2. Extractor upgrade with an offline test bench (relation guidelines, entities
   restricted to the observation, newest step only). The LLM extractor wrote 139 of 365
   false edges; the Committer uploaded 118 edges although it never sees one.
3. StateAct agent format, greedy decoding and worked examples for ALFWorld; prompts
   moved to text files shared by every arm.
4. WebShop rerun with a real budget: the overnight run used 1 round x 1 step, so all
   350 runs scored 0.
