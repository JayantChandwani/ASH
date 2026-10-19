# Plan: federated knowledge sharing (October 2026)

This replaces the "task-agnostic knowledge" framing. Read it top to bottom; each
step is small and is checked before the next one starts.

## 1. What we are claiming

We look at the project as federated learning (FL). The shared knowledge graph
(KG) plays the role of the global model, and each agent is a client.

| FL idea | Here |
|---|---|
| model architecture, agreed in advance | the relation set |
| local training | local extraction |
| model update | the facts a client adds or retracts in a round |
| aggregation | the server combining facts into one graph |
| robust aggregation | protecting the graph from weak clients |
| compression | sending only changes |

Two claims, both measurable:

1. **Communication efficiency.** Agents reach the same task result while sending
   far fewer bytes than sharing raw observations.
2. **Robustness to weak clients.** A client that extracts badly (false, missing or
   junk facts) cannot easily damage the shared graph.

**Privacy is a rule, not a claim.** The server is trusted and holds every fact.
The rule: nothing a client receives may say which other client contributed what.
With only two clients a client can still work out the other's facts by
subtracting its own; that limit goes in the paper as one sentence.

## 2. Where we are

From the first full run (`docs/VERTEX_COVER_RESULTS.md`, 144 runs, code
`950f305`):

- With the rules extractor the KG is **exact**: every edge shared, no false edge,
  every answer correct. Transport, alignment, retrieval and change-only uploads work.
- The LLM extractor adds about 2.3 false edges per run, misses about 20% of
  edges, and is about 7x slower.
- **No sharing arm beats `none` overall.** Sharing helps on `ws` graphs and hurts
  on `ba` graphs.
- The bottleneck is the **Committer**: it sets one node at a time and never
  builds a cover that is both complete and minimal, even with every edge.
- The KG uses about 7x less prompt text than raw sharing, but uploads more items.

So the task must become measurable before any sharing claim can be tested.

## 3. Decisions taken

- **No task-agnostic knowledge.** Facts only need to help agents in this run.
- **Remove the causal relations** (`REQUIRES`, `CAUSES`, `PREVENTS`,
  `DOES_NOT_AFFECT`). An agent cannot check a causal claim against anything it
  observes, so it cannot be filtered or rated. Six relations remain:
  `LOCATED_AT`, `HAS_STATE`, `HOLDS`, `CONNECTED_TO`, `PART_OF`, `IS_A`.
- **No strict schema.** Instead of hand-made rules, agents are nudged towards
  useful facts by feedback on which facts they actually used.
- **Two separate scores per fact.** *Support* says whether clients agree it is
  true; *usefulness* says whether it helps. A useful-looking false fact must not
  win just because it is used.
- **Only the Scout sees the score.** This stays as designed; the results
  document's suggestion (F3) to give it to the Committer is not taken.
- **One Scout and one Committer per graph.** Several Scouts are not planned for
  now. Consequence: no two clients ever report the same kind of fact, so a weak
  client cannot be outvoted. Protection against weak clients must come from
  checks on each fact and from usefulness, not from voting (see E2).

## 4. Steps

Each step has what, why, and how we check it.

### Step 0. Save the current state (done)

Squashed and pushed as `950f305`.

### Step 1. Server stamps rounds; remove causal relations

- **What:** the server sets each fact's round and ignores the client's. Drop the
  four causal relations and the now-useless `kind` field.
- **Why:** a buggy or weak client can currently claim a later round and overrule
  everyone. Causal facts cannot be checked (section 3).
- **Check:** a server self-check where a client sends a fake round. The four
  causal relations sat last in the tuple, so ids 0-5 do not move and old run
  logs stay comparable.

### Step 2. Measure bytes and trim the download

- **What:** record the bytes each client uploads and downloads per round. Stop
  broadcasting what clients never use: concept embeddings, relation matrices and
  descriptions.
- **Why:** the efficiency claim needs real numbers. The download is currently the
  largest waste.
- **Check:** bytes per round before and after, on the same run.

### Step 3. Make the task measurable

From the results document (fixes F1, F2, F5):

- **What:**
  - a `scripted-committer` arm that computes a greedy cover from the edges it
    retrieved. This is the upper bound for what the shared facts allow.
  - a whole-cover action for the Committer (`{"cover": [...]}`) with a simple
    step-by-step procedure in its prompt, instead of one node per action.
  - per-graph-family results in `summary.json`, and a record of which true edges
    were actually in the Committer's prompt at each step.
- **Why:** without this, a good KG and a bad Committer look the same as a bad KG.
- **Check:** the scripted arm should reach about 1.0 when the KG is complete. If
  it does and the LLM arm does not, the problem is the Committer, not the KG.

### Step 4. Give retrieved facts ids

- **What:** each fact in the prompt gets a short id, like
  `[f12] (Tyler, CONNECTED_TO, Cheryl)`.
- **Why:** the agent needs a way to point at a fact.

### Step 5. The agent cites the facts it used

- **What:** the action reply gets a `"used": [...]` field. It is only recorded.
- **Check:** how often agents cite, and whether cited facts are true and relevant.
  A small sample is checked by removing a cited fact and asking again: if the
  action stays the same, the citation was not real.

### Step 6. The server keeps usefulness counts

- **What:** per fact, how often it was retrieved and how often it was cited.
  Logged and shown in the KG viewer; it changes nothing yet.

### Step 7. Use usefulness in retrieval

- **What:** rank facts by relevance x usefulness. New facts start with a high
  weight so they get a fair chance. A config switch turns it on or off.
- **Check:** same runs with the switch on and off. Compare the share of cited
  facts per prompt, bytes sent, and the score.

### Later, once steps 1-7 work

- **Weak clients:** made either with the LLM extractor on a small model, or with
  the rules extractor plus noise at a set rate.
- **Free fact checks:** a fact is kept only if its entities appear in the
  client's own recent observations (a free version of ODKE+'s grounding check).
- **Several Scouts and client reputation:** not planned for now. They are the
  only way to outvote a weak client, so they come back if E2 shows checks and
  usefulness are not enough.
- **Feedback to extractors:** the broadcast carries a few of the most useful
  facts, shown in the extraction prompt as examples. This is how a shared
  grammar can emerge.
- **New relations:** extractors may propose relations, and the server merges
  synonyms by embedding, as it already does for entity names.
- **Second task:** Matching, where an agent cannot answer without an edge, so
  the score directly measures whether the KG was used.

## 5. Experiments

| | Question | Arms | Main measures |
|---|---|---|---|
| E1 | Efficiency | raw sharing, KG with full upload, KG with changes only; graph sizes 8, 16, 30 | bytes up and down per round, bytes to reach a set edge recall, task score |
| E2 | Weak clients | one Scout made weak at set noise levels; fact checks and usefulness off and on | KG precision and recall against the true graph, task score, how long false facts survive |
| E3 | Usefulness feedback | step 7 switch off and on | share of cited facts per prompt, junk facts over rounds, bytes, task score |

All arms run on the same graphs and seeds; results are paired by task and
reported per graph family.

## 6. Pitfalls to watch

- **Useful is not true.** Keep support and usefulness separate (section 3).
- **Rich get richer.** Only retrieved facts get rated; new facts need a fair start.
- **Citations can be fake.** Models cite facts they did not rely on; step 5's
  removal check measures this.
- **Weights alone do not change extraction.** For a grammar to emerge, feedback
  must reach the extractors (Later section).
- **Free relations create synonyms** ("linked_to", "adjacent"). The server must
  merge them.

## 7. Reading list

Extraction quality:
- ODKE+ (Apple, 2025, arXiv 2509.04696): ontology snippets, grounding check,
  corroboration across sources.
- Wikontic (EACL 2026, arXiv 2512.00590): typing and checking facts against Wikidata.
- EDC (EMNLP 2024, arXiv 2404.03868): extract freely, then map onto a schema.
- Grammar-Constrained Decoding (EMNLP 2023, arXiv 2305.13971).
- GLiREL (NAACL 2025, arXiv 2501.03172): a small, fast relation extractor.

Measuring fact usefulness online:
- Memory Worth (arXiv 2604.12007): success and failure counters per memory.
- ContextCite (NeurIPS 2024, arXiv 2409.00729): which context caused an answer.
- ALCE (EMNLP 2023, arXiv 2305.14627): getting and checking citations.
- Self-RAG (ICLR 2024, arXiv 2310.11511): rating retrieved passages.
- REPLUG (2023, arXiv 2301.12652): the LLM's signal improving retrieval.
- LinUCB (WWW 2010, arXiv 1003.0146): online ranking that still tries new items.

Suggested order: ODKE+, Memory Worth, ALCE.

## 8. Open questions

1. Does the Committer get a whole-cover action (step 3), or stay one node at a time?
2. With one Scout, E2 can only show that checks and usefulness limit the damage
   a weak Scout does; it cannot show the weak Scout being outvoted. Is that
   claim strong enough for the paper?
