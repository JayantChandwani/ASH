# Revised research plan (October 2026)

Supersedes the earlier research direction, RFC and standing experiment plan,
which are kept in `~/archive/ash_docs/` for reference. Read together with
`FUTURE_PLAN.md` (the current claims and environment order) and
`VERTEX_COVER_RESULTS.md` (the first full grid). Code state: `182df59`.

## 1. Where we are

Built and verified:

- federated delta protocol: clients upload asserted/retracted changes, the
  server stamps the round, single-valued conflicts resolve newest-round-first,
  symmetric facts are canonical once (`cb26ee9`)
- two AgentsNet tasks, both parity-checked against upstream scoring: vertex
  cover (4160 answer sets) and matching (55730 answer sets), 0 mismatches
- three sharing arms behind one interface: `none`, `global_alignment` (PPR),
  `text_notes` (BM25)
- payload byte accounting per client per round (`cb26ee9`)
- a paired, resumable experiment runner with a protocol lock (`950f305`)

Measured, from `VERTEX_COVER_RESULTS.md` (36 tasks x 4 arms, 144 runs):

| arm | perfect | mean score | coverage | shared | ctx chars | s/run |
| --- | --- | --- | --- | --- | --- | --- |
| `none` | 1/36 | 0.501 | 0.874 | 0 | 0 | 15 |
| `global_alignment:rules` | 0/36 | 0.480 | 0.698 | 22.6 | 486 | 21 |
| `global_alignment:llm` | 0/36 | 0.541 | 0.644 | 23.7 | 421 | 150 |
| `text_notes` | 0/36 | 0.496 | 0.765 | 29.9 | 3379 | 65 |

## 2. The central problem

**P1 ("sharing is needed") is not demonstrated.** Every paired comparison
against `none` straddles zero:

| arm | score diff vs `none` | 95% CI |
| --- | --- | --- |
| `ga:rules` | −0.021 | [−0.146, +0.111] |
| `ga:llm` | +0.040 | [−0.067, +0.139] |
| `text_notes` | −0.005 | [−0.153, +0.139] |

The aggregate is hiding a real interaction. Stratified by graph family:

| arm | `ws` | `ba` | `dt` |
| --- | --- | --- | --- |
| `ga:rules` | **+0.311 [+0.102, +0.521]** | **−0.174 [−0.313, −0.050]** | −0.201 [−0.390, +0.007] |

The knowledge graph itself is not the problem. Under the `rules` extractor it
is **exact**: 14.58/16 true edges, **0.00** false edges, edge recall 1.00,
every shared answer matching the environment. The transport, alignment, PPR
retrieval and delta sharing are validated.

The bottleneck is the **Committer**: one node per action, no representation of
the cover it is building, set-cover reasoning done in-head. With the complete
graph it under-covers (0.698); when it does cover fully it over-covers (7.18
coordinators against an optimum of 5, 5.18 non-essential). It never lands on a
cover that is both complete and minimal.

**Consequence for planning.** Every experiment below is *support* for a claim
that has not yet landed. Ordering matters more than the list. Make P1 hold on
one task before broadening.

## 3. The proposed experiments, reviewed

| # | item | verdict | why |
| --- | --- | --- | --- |
| 1 | global alignment | **demote to a gate** | with literal node names `attach_distance` never fires, so no end-to-end experiment tests alignment at all. Fix `syn_alignment.py` into a small sanity gate: synonyms attach, distinct names do not merge, at the chosen distance. A guard against silent misalignment, not a paper result. |
| 2 | end-to-end on datasets | **keep, but it is not ready** | needs F1 (whole-cover action), F2 (scripted ceiling), F5-1 (per-decision retrieval recall), per-family CIs and repeats. Without the scripted ceiling a KG failure and a policy failure are indistinguishable, which is what made the 144-run grid hard to read. |
| 3 | multi-hop retrieval vs regular | **keep, do it first** | needs no agents and is nearly free. Evidence already exists in `syn_alignment.retrieval_check`: `("target", "PART_OF", "road")` is retrieved for the query `"drone"` with **no query tokens at all**. Formalise: recall of hop-k facts as a function of k, PPR vs BM25 vs flat top-k vs random. |
| 4 | communication efficiency | **keep, but it currently loses** | KG uploads 159 kB and downloads 383 kB on `ws_8_0` (2 rounds x 1 epoch); `text_notes` uploads 1.6 kB and downloads 0. The win is on **context** (486 vs 3379 chars, ~7x), not bytes. Two different costs; report both, plus wall time (the llm extractor is ~7x slower). |
| 5 | heterogeneous agents | **keep, scoped down** | this is where `ConceptStore` does real work, and it is the only experiment that supports "heterogeneous" in the project name. Cheapest version: give each client a private vocabulary (Scout says "Tyler", Committer says "agent_7") so attach/mint must resolve them. |
| 6 | sabotage resistance | **fold into E2** | with one agent per role there is no voting, so resistance can only come from fact-level checks. Add a lying-client arm (false edges at a set rate) and measure survival time and score degradation. One extra arm on an existing experiment, not a new one. |
| 7 | privacy | **keep, but reframe** | see §5. The proposed "hard to trace" claim is false as currently designed. The defensible claim is field minimisation, which is measurable and won. |

**Items 1 and 5 are the same experiment.** Alignment only matters under
heterogeneity. Drop 5 and 1 must be dropped too, and the framework reduces to
"shared fact store + PPR retrieval" — a materially smaller claim than the
project name.

## 4. What the roadmap is missing

**(a) The centralized RAG ceiling does not exist.** No arm implements it, yet
it is the reference for every claim. Build it before any other baseline.

**(b) The decisive control: KG *without* retrieval.** The current comparison
(KG+PPR vs text+BM25 vs none) confounds **representation** with **retrieval**.
Add:

- all shared facts placed in the prompt with no retrieval
- random retrieval at the same k

without these, a win cannot be attributed to PPR at all.

**(c) `retrieve_k` sweep.** Separates "the facts were missing" from "the facts
were present and ignored". One grid axis.

**(d) Repeats.** Single runs at T = 0.6 are not comparable. Every claim needs a
spread, not one sample.

**(e) F5-1 as a prerequisite, not an experiment.** Per-decision retrieval
recall — what was actually in the prompt at each step. Without it no arm
difference is attributable.

**(f) Match the measurement to the task.** `rejected` is a quality signal on
vertex cover (bad answers are refused) but not on matching (any node name is
accepted, and the score judges it). `distinct_inspected` replaces
`repeated_inspections` once the budget exceeds the node count.

## 5. Privacy

### 5.1 The proposed framing, and where it breaks

The working framing was: the agent does not share sensitive information such as
its current state, and it should be hard to trace facts back to one agent.

Two problems.

**The Scout's job is to share its observation.** `(A, CONNECTED_TO, B)` is the
raw observation in a schema. It is one relation name away from the data.

**Tracing is trivial by fact *type*, not by retrieval cleverness.** With one
agent per role and disjoint roles, any `CONNECTED_TO` fact is necessarily the
Scout's and any `HAS_STATE` fact is necessarily the Committer's. No retrieval
mechanism can break that; it is structural. A reviewer will attack the claim in
one sentence.

### 5.2 What is true, and is still a win

The KG arm publishes a **projection** of the observation; `text_notes` publishes
the whole thing. Measured directly:

```text
Scout raw observation : {agent, inspected, nodes, score}
KG arm publishes      : (A, CONNECTED_TO, B)                      <- score never leaves
text_notes ships      : {"agent": "scout", "inspected": {"A": ["B"]},
                         "nodes": [...], "score": 0.0}            <- score leaves
```

Field-level minimisation is a real, auditable, per-field advantage. That is the
claim to make, not anonymity.

### 5.3 A leak to fix now

`AlignmentClient._gloss` builds `"Tyler (subject of CONNECTED_TO)"` **from the
client's own facts**, sends it on the uplink, freezes it into the concept slot
at mint, and `broadcast` sends it to every client. Nothing on the client ever
reads `self.glosses`.

So every client currently learns, per entity, which predicates *some* client
holds about it — and with disjoint roles that identifies which one. Removing
`glosses` from the broadcast costs nothing: it is unused, so there is no
behaviour change, and it removes both a leak and a per-round payload.

### 5.4 The tension: attribution is what makes retraction safe

`facts[key] = {source: round}` is how `retract` removes **only the retracting
client's** support. Hide the source and any client can withdraw any other
client's fact. Source anonymity and safe retraction are therefore in direct
conflict. The options are:

- **two or more agents per role**, so fact type no longer identifies the source
  (the only clean route, and it is also what makes voting on weak clients
  possible)
- **anonymous counts with no retraction**
- **cryptographic commitments** (heavy; changes the protocol)

This is a design finding worth stating, not a problem to hide.

### 5.5 Keep four dimensions separate

| dimension | question | status |
| --- | --- | --- |
| field minimisation | which observation fields leave the client? | measurable; the KG wins (§5.2) |
| source attribution | who can link a fact to a client? | structurally broken with one agent per role |
| content inference | what does the shared graph reveal about the hidden state? | inherently high; sharing the graph is the point. This is the utility/privacy frontier — plot it, do not claim it away |
| composition | does the accumulated graph reveal more than a snapshot? | compare round 1 against round 8 |

### 5.6 The privacy experiment to run

**Reconstruction attack.** Threat model: the server is trusted, a client is
honest-but-curious. Give the adversary the shared store and ask it to recover
each client's private observation — which nodes it inspected, the score, its
answers. Report precision and recall per arm.

| arm | expected reconstruction |
| --- | --- |
| centralized RAG | ~everything (one store holds every observation) |
| `text_notes` | high: it ships the observation JSON, score included |
| `global_alignment` | lower: typed projection, the score never leaves, but fact type still identifies the role |

That is a computable number with a clean predicted ordering, and it is honest
about the one thing that cannot be fixed without changing the contribution
protocol. State the type-based attribution limit in one sentence, alongside the
existing two-client subtraction limit.

### 5.7 What we admit

The claim is deliberately weak, and these limitations belong in the paper next
to it rather than in a footnote:

- the server sees every fact and which client asserted it
- with one agent per role, fact type identifies the source
- with two clients, subtracting its own contribution recovers the other's
- no unlinkability, and no defence against an adversarial server
- no protection against inference from the facts themselves: the shared graph
  reveals what it is meant to reveal, because that is the utility

Privacy is therefore a stated boundary with measured leakage — never a claim of
confidentiality, and never scored against another arm.

## 6. Order of work

```text
0. Measurement prerequisites
     per-decision retrieval recall (F5-1), repeats, scripted ceiling (F2)
1. Retriever ablation            (§3 item 3; offline, no agents, decisive)
2. Whole-cover action (F1)       make P1 hold on one task
3. Baselines and controls        centralized RAG, KG without PPR, random retrieval
4. Communication efficiency      §3 item 4, after removing the prototype broadcast
5. Privacy                       field audit + reconstruction attack (§5.6)
6. Heterogeneity                 private vocabularies; alignment becomes load-bearing
7. Weak and lying clients        extra arms on E2
```

Item 1 before item 2 because it is cheap and it either justifies PPR or removes
it. Item 2 before everything else because P1 is the claim.

## 7. Out of scope for now

- **several agents per role**: the only clean route to real source anonymity
  (§5.4) and to outvoting a weak client. Revisit if field minimisation and
  fact-level checks prove insufficient.
- **free relations proposed by extractors**: the relation set stays closed to
  *extractor-proposed* relations. It does have to grow for new environments —
  see §8.6.

## 8. Environment candidates

### 8.1 How to judge a candidate

Text is strictly more expressive than triples — `cut the egg` contains
`(egg, REQUIRES, cut)` — so a graph can never win on expressiveness, only on
**who decides what gets shared, and when**. An environment justifies a graph
when these hold:

| property | why messaging loses |
| --- | --- |
| consumer unknown at publish time | text needs an addressee |
| producer unknown at query time | you cannot ask someone you do not know exists |
| facts compose across two or more producers | needs a mediator who knows both |
| facts are reused across turns and agents | text is transient; re-send each time |
| fact volume exceeds any context | text must select at write time, a graph at read time |
| asynchronous lifetimes | both agents must be in the conversation |
| N-to-N rather than 1-to-1 | text is O(N*M) messages |

**The counter-criterion.** If the natural solution is "A tells B what to do",
the environment tests messaging, and the graph can only lose. That is the
precise reason Collab-Overcooked was dropped: its published baseline *is*
natural-language communication between two agents.

### 8.2 The diagnostic that comes before any of them

Run the KG arm and the `text_notes` arm on the same tasks. **If `text_notes`
matches the KG, the environment cannot justify a graph** — stop and pick
another. The gap between them is the contribution, and it should be reported
alongside every result so "the graph was needed here" is measured rather than
assumed.

This also re-reads the first grid: `text_notes` tied with `global_alignment`
partly because AgentsNet does not justify a graph (16 edges, two agents,
synchronous rounds, every fact used once). No policy fix changes that.

### 8.3 Status

| environment | consumer unknown | composes | volume >> ctx | async | N-to-N | status |
| --- | --- | --- | --- | --- | --- | --- |
| AgentsNet vertex cover / matching | partial | no | no | no | no (2) | in use; weak |
| Collab-Overcooked | no | no | no | no | no (2) | rejected |
| tau2-bench | n/a | n/a | n/a | n/a | no (1) | external validity only |
| **OpenRCA 2.0** | yes | yes | yes | yes | yes (3) | **potential** |

### 8.4 OpenRCA 2.0 — potential

Root-cause analysis on microservice incidents. The agent receives multi-modal
telemetry — **traces, metrics, logs** — and must name the root cause as a set of
`(service, fault_kind)` pairs, **draw the failure propagation as a directed
causal graph**, and pair every claim with a re-executable SQL query as evidence.
**No dependency graph is provided**, so the agent must infer the topology too.

Data: 500 evaluable instances curated from 8137 injected runs, over three
architecturally distinct systems (TrainTicket, DeathStarBench Hotel Reservation,
OpenTelemetry Demo; 9-44 services), 27 fault types, **7.5 verified causal edges
per instance**.

Two metric layers. Outcome: `EM`, `Precision`/`Recall`/`F1` over the
`(service, fault_kind)` pair set, and `AnySvc` (names at least one correct
service, ignoring kind). Process: `Path Reachability` (a valid path from a
correct anchor to a ground-truth alarm node), `Node F1`, **`Edge F1`** (predicted
directed graph against the verified one), and `SQL Exec`. Published frontier
means: `EM` 20.7, `F1` 34.1, `Recall` 33.2, `AnySvc` 76.0, `PR` 61.5,
`Node F1` 62.2, `Edge F1` 43.4 — the 18.8 pp gap between Node and Edge F1 holds
for every model, and "ungrounded diagnosis" (AnySvc without PR) is 14.5 pp.

Why it fits: the topology is withheld (discovery is the task); the facts compose
across three modalities (none identifies the cause alone); and **the process
metric scores exactly the artefact our store holds** — a directed graph. If the
KG cannot beat `text_notes` on `Edge F1`, the mechanism has no support.

**Open before committing:** the Hugging Face `openrca2-lite-v1` set is **635
cases across 5 systems**, which is not the paper's 500 across 3, and `lite-v3`
reports cyclic service graphs in some cases where a metric becomes
`applicable=False`. Access is gated (401 unauthorised). `fault_kind` carries half
of `F1`, so a correct service with the wrong kind scores zero for that pair.
Verify the released eval code and the actual instance set first.

### 8.5 What any of them requires first

The relation set has to grow, and per-task subsets have to exist so that growing
it does not touch AgentsNet's extractor schema:

- `OBSERVED` — multi-valued, temporal; `HAS_STATE` is single-valued and cannot
  carry a stream of measurements. Needed by OpenRCA.
- directed causal relations return anyway (`FUTURE_PLAN.md` §6), which covers
  what a dependency graph needs.

Per-task relation subsets also keep the 144-run grid comparable: AgentsNet keeps
exactly `HAS_STATE` and `CONNECTED_TO`.
