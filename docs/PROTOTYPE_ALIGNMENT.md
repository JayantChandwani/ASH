# Prototype-grounded alignment — as built

**Date:** 2026-09-30 · **Sources:** the code, not the design docs.
Read together: `ash/global_alignment/{concepts,client,server,relations,ppr}.py`,
`ash/{kg,retrieval}.py`, `experiments/syn_alignment.py`.

> **What this replaces.** The anonymous E/M loop (per-client trainable heads,
> `concept_map`, soft-target `fit`/`distill`, agreement mining) collapsed on
> the synonym test — all 12 entities onto one slot, `consistency = 1.0`
> vacuous. It is deleted (no references remain; verified by grep). Grounding
> now comes from shared embedding space, not learned heads.

---

## 1. Position on privacy (RQ-P)

The server stores per-slot **words, glosses, and prototype embeddings** —
but never trajectories, observations, or weights. Reading of RQ-P used here:
"raw observations never leave" forbids trajectories; entity abstractions
(words/embeddings of distilled concepts) are the *semantic updates* the
constraint explicitly permits. v1's FedE already shared concept strings in
its registry; opaque indices were stricter than the research question
demands. Residual leak acknowledged: rare slots de-anonymize under
nearest-neighbor probing by an honest-but-curious server. Mitigations
(quorum-gated publication, DP noise) deferred — see §7.

## 2. Pieces

- **Client** (`global_alignment/client.py:36`) — no trainable weights.
  Holds a local `KGStore`, a frozen injected `encode_fn`, and frozen copies
  of the broadcast frame. `fit()` is a no-op kept for `FLClient`
  compatibility; extraction populates the store.
- **Server** (`global_alignment/server.py:24`) — owns one `ConceptStore`
  (`concepts.py:47`), relation matrices `G[r]`, and a deduped evidence log.
  (A relation scorer MLP trained on prototype pairs was removed in 2026-10.)
- **Runner** (`experiments/syn_alignment.py`) — owns the loop and the eval.
  No training logic lives here either.

## 3. Message protocol

Uplink per client (`client.py:199`):
`{"source", "entities": [(name, emb, gloss)], "triples": [(s_name, r_idx, o_name)]}`
— `r_idx` indexes the 10 fixed `RELATIONS`; unmapped predicates are
dropped. Gloss is currently a template from local triple roles
(`client.py:183`: `"quadcopter (subject of REQUIRES; …)"`); the
extractor-LLM gloss field is reserved, not yet wired.

Downlink per round (`server.py:80`): `{"prototypes", "labels", "glosses",
"relation_matrices", "n_slots", "relations"}`. Clients adopt it frozen and
render slots into local vocabulary via nearest-local-word
(`client.py:199`); slots with no near local word are novel concepts, for
which the server gloss is the fallback (see §5).

## 4. Slot lifecycle (`concepts.py`)

Record: `prototype` (running-mean embedding), `mass` (member weight),
`label` + `label_emb` + `gloss` (frozen at mint), `aliases: {word: count}`,
`source` (minting client).

- **Mint:** nearest prototype farther than τ (cosine distance) — or no slots
  yet. Label/gloss/source set once.
- **Attach:** nearest within τ. Prototype folds in count-weighted
  (`(mass·p + w·e)/(mass + w)`: young slots swing fast, mature slots barely
  move), `aliases[word] += 1`. Attachers never rename.
- **Relabel:** when the prototype drifts farther than τ from `label_emb`,
  the most frequent alias takes over. Frequency is the vote; deterministic.
- **Relational veto** (`server.py`: pass 2 of `aggregate`): a same-call mint
  is re-examined against the *pre-round* matrices — support flows from
  triples with already-grounded neighbors (`G[r][X, o]` as subject,
  `G[r][s, X]` as object). If an existing slot wins with support ≥ κ
  (default 0.3) *and* sits within `tau_wide` (default 2τ) semantically, the
  mint is undone (`detach`: mass/aliases reversed, ghost slot reclaimed if
  trailing) and the word folds into the winner instead. Relations propose,
  distance disposes. Veto stays off until pre-round evidence ≥
  `min_evidence` (default 2): round-0 structure is noise, not signal.
- **Idempotency** (`server.py:44`): re-sent `(source, word)` pairs skip
  re-folding; re-sent `(source, s, r, o)` triples skip evidence/`G`. Static
  rounds change nothing (verified: slot mass stays 3.0 across rounds).

## 5. Retrieval

`server.labeled_triples()` renders grounded slot triples with slot labels;
the result feeds the unchanged `PPRRetriever` over a `KGStore`
(`retrieval.py`, `ppr.py` — untouched by this redesign; the `KGStore` seam
paid off). Slot ids ride along so clients can re-render locally.

## 6. Experiment (`experiments/syn_alignment.py`)

4 ground-truth concepts × 3 synonyms (disjoint dialects per client A/B/C),
same 3 relational triples each, K unbounded (slots mint freely), encoder
nomic-embed-text via ollama (MiniLM weights uncachable here yet — CDN
~1KB/s; `sentence-transformers==6.1.0` declared in `pyproject.toml`,
encoder is one injectable function so the swap is a one-line change).
`accumulator` was dropped from the vocab: nomic places it nearer a foreign
concept (0.558) than `battery` (0.583) — unseparable by any threshold;
`cell` (0.358 vs 0.535) replaces it.

Loop: send → ground → broadcast → render → measure, 2 rounds (round 2
tests idempotency), τ sweep, plus a phased-join test: A+B establish the
ontology in round 1; a newcomer speaking the orphaned synonym
`accumulator` (0.583 from `battery`, nearer a foreign concept) joins in
round 2. Pure distance mints it solo; the veto attaches it to `battery`
(slots stay 4, aliases gain `accumulator`):

| τ | slots | Hits@1 | MRR | consistency | purity | reading |
|---|-------|--------|-----|-------------|--------|---------|
| 0.3 | 5 | 0.917 | 0.958 | 0.833 | 1.000 | clean split (`objective` solo) |
| 0.4 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | exact: aliases, rendering, retrieval all correct |
| 0.55 | 1 | 1.000* | 1.000* | 1.000* | 0.250 | full merge; starred metrics vacuous |
| join | 4 | — | — | — | 1.000 | orphan rescued by veto (see above) |

Calibrated window: every correct attach ≤0.368 apart, every must-separate
pair ≥0.49 (`battery`–`drone` at 0.49 is the tight edge). At τ=0.4 the run
prints 4 exact alias sets, B renders all slots in its own dialect, and the
retrieval check passes including the token-less 3-hop fact
(`target PART_OF road` on a `drone` query).

> **Metric discipline (load-bearing).** With ≤1 slot occupied, Hits@1/MRR/
> consistency are trivially 1.0. Never read them without slot count and
> alias purity beside them. Hits@10 is vacuous for any K≤10 (reported
> Hits@2 during the E/M era instead).

## 7. Limits and next steps

1. **Veto is one-directional.** It rescues over-splits (orphan → home via
   relations). The reverse — splitting a semantic merge the relations
   dispute (`battery`–`drone` at 0.49 currently lands correctly by τ luck,
   not by referee) — is unbuilt and needs its own failing test.
2. **No mid-run dynamics tested.** Mint-under-drift, relabel triggers,
   velocity decay, extractor-driven novelty — implemented, unexercised.
3. **Scorer unevaluated** (resolved 2026-10: removed). It trained on prototype pairs; no test showed
   value over raw `G` lookups. Keep running, depend on `G`.
4. **Gloss is a template.** Extractor-LLM descriptions and τ as a wired
   config (currently a probe/test argument) are open.
5. **Privacy residual** (§1): words at the server; rare-slot probing.
   Quorum/DP deferred.
6. **MiniLM swap pending** on weights download; expected to move the
   window, not the mechanism.
