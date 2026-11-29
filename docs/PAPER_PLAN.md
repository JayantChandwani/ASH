# Paper plan (ACL / ARR, early January)

Revised 2026-11-29 after the alignment test. It replaces the 2026-11-26 version. The
thesis and the paper share these research questions. What is run and measured is in
`docs/EXPERIMENT_PLAN.md`; what is left to build is in `docs/IMPLEMENTATION_PLAN.md`.

## The new angle (2026-11-29)

The alignment test showed that name alignment is **necessary but not novel**:

- With exact names, agents that format names differently share **nothing**
  (cross-agent recall 0.00 from the first noise level on).
- Simple string methods already solve format and joined or split words.
- Each matcher wins on one kind of noise: embeddings on paraphrases (cross-agent
  recall 0.88 against fuzzy 0.78, ALFWorld, mxbai), fuzzy matching on typos (0.96
  against 0.77).

A normaliser, then fuzzy matching, then embeddings is standard entity resolution,
so alignment is **no longer a research question or a contribution**. It stays in
the paper in two places:

- **Method:** names are aligned on the server, with no shared ID table agreed in
  advance (the difference from FedE-style methods), and an instance-number guard
  keeps `mug 1` and `mug 2` apart.
- **Robustness analysis** (with the ablation): exact names against the combined
  matcher and each of its parts, at noise levels N0-N4. The **combined matcher**
  (normaliser, then fuzzy, then embedding, with the guard), built on top of the
  existing `ConceptStore`, is our alignment method. Building it is held for now.

## Claim

One idea, tested three ways:

> **A declared relation schema decides both how the shared store settles conflicts
> and how it is searched.** The server needs no model call, and a new environment
> needs a schema file, not new code.

- **Conflict handling:** relation properties (`single_valued`, `shared_slot`,
  `symmetric`) decide which new fact replaces which old one.
- **Retrieval:** the same properties (plus `object_entity`) decide which names are
  entities the walk may use and which are values, so a shared value such as `Yes`
  never becomes a hub. The walk starts from the agent's screen words and its own
  goal.
- One server and one retriever serve AgentsNet, ALFWorld and WebShop.

## Contributions

1. **A schema-driven shared memory for agents with different action spaces:**
   conflict handling and retrieval both follow from declared relation properties,
   with no model call on the server.
2. **Evidence against the obvious alternatives:**
   - conflict handling is as correct as LLM-decided memory updates (Mem0-style,
     Zep-style) with no model calls;
   - retrieval gives more correct beliefs than lexical, dense and untyped graph
     retrieval over the same store;
   - end to end, the framework gives the best success and belief accuracy per
     character of shared context.
3. **An evaluation method for shared knowledge:**
   - belief probes, which show when a team succeeds while believing false things;
   - per-component tests with controlled change;
   - a two-role WebShop (searcher and buyer) in which both agents act and each
     needs the other.

## Research questions

| RQ | Question |
| --- | --- |
| RQ1 Conflict handling | Does conflict handling by relation property type keep the shared store correct as the world changes, as well as LLM-decided memory updates and without a model call per fact? |
| RQ2 Retrieval | Over the same shared store, does typed retrieval lead agents to more correct beliefs than lexical, dense and untyped graph retrieval? |
| RQ3 The whole system | Does the framework give the best success and belief accuracy per character of shared context, and does each part contribute? |

Plus the **robustness analysis** (naming noise) and the **ablation**, reported with
RQ3.

**The thesis text still has the old four RQs** (RQ1 alignment). Update it to match:
RQ1 conflict handling, RQ2 retrieval, RQ3 the whole system.

## "Federated": what we can and cannot claim

- **Can claim:** each agent extracts facts locally; only typed facts leave the agent,
  never raw observations; the server merges them and serves each agent; no ID table
  is agreed in advance.
- **Cannot claim:** any privacy guarantee. Privacy is never measured. Say "raw
  observations stay local", nothing stronger.

## Two kinds of experiment

- **Scripted episodes (RQ1, and the robustness analysis).** No LLM agents, exact
  truth from the environment, the same input for every variant, and settings for how
  much changes. Needed because the recorded live runs barely change the world (in 60
  ALFWorld episodes an object is seen in two places 0.55 times per episode).
- **Live runs with belief probes (RQ2, RQ3).** LLM agents acting. Retrieval is judged
  by its effect on beliefs, so it is tested live.

All state-of-the-art baselines are **reimplemented** inside the framework, following
their papers' published steps and prompts, and labelled as such ("Mem0-style update,
following Chhikara et al. 2025").

## Where we stand

- **First full paper grid** (7B, lookup, before the WebShop redesign): ours ahead on
  vertex cover (0.62 vs. 0.50), tied on matching, behind on ALFWorld (0.18 vs. 0.28,
  traced to retrieval). Its WebShop numbers are obsolete: WebShop now has a searcher
  and a buyer.
- **Changes since then** (committed): WebShop searcher and buyer; option values as
  entities; agents search with their own goal; typed PPR seeds from matching values;
  instance-number guard; degree-normalised typed PPR.
- **Alignment test** done (see above).
- **WebShop smoke runs** (5 tuning goals, Ollama 7B): the mechanics and the sharing
  work (ours 0.13, `none` 0.00); the prompts still need tuning on vLLM.
- **Not yet run:** the RQ1 scenarios and the RQ2 pilot. **The paper now rests on
  them**, so both run before the framing is fixed.

## Order of work (fail fast)

1. **RQ1 scenarios** (`docs/CONSISTENCY_PLAN.md`) and, in parallel, the **RQ2 pilot**
   on ALFWorld tuning tasks (typed PPR, lookup, BM25, dense; `decision` probes).
2. WebShop prompt tuning on vLLM (goals 500-519; `none`, solo, ours).
3. The combined matcher and the robustness analysis.
4. Budget caps, the full memory arms, then the live runs: RQ2 on every grid, the RQ3
   frontier and ablation, three models.

## Gates

Each gate's rule is fixed before its results are seen.

- **After the RQ1 scenarios:** if property types are not clearly more correct than
  append-only and untyped overwrite, rethink the claim before any live runs.
- **After the RQ2 pilot:** if no retriever gives clearly more correct beliefs than
  lookup, RQ2 reports that lookup is enough, and lookup stays our retriever.
- **Go/no-go before submitting:** submit only if ours is on or above the baselines'
  curves in the RQ3 frontier on most grids and RQ1 or RQ2 supports its claim.
  Otherwise a workshop paper from what exists, or stop.

## Rules that still hold

- Tuning only on tuning tasks (AgentsNet index 3, ALFWorld `valid_seen`, WebShop
  goals 500+), applied to every arm equally.
- Prompts in shared text files; temperature 0; no echo in any arm.
- One decision rule per component, fixed before its results are seen.
- No new ideas once the live runs start.
