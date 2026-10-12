# Research Plan — Protocol, Hypotheses, and Decision Rules

This document is the **standing experiment plan** governing ASH's evaluation.
It exists to replace intuition-driven small runs ("a few seeds, decide by eye")
with the scientific method: one small, falsifiable hypothesis at a time, a
frozen measurement protocol, pre-registered decision rules, and a written
result note before any next step is built.

Scope: the evidence portfolio is **multi-environment**. The first paper uses
two environments: **AgentsNet vertex cover** with a Scout and a Committer
(`docs/VERTEX_COVER_ENV.md`) as the controlled primary, and one richer second
environment chosen from Collab-Overcooked, τ²-bench and the AWS multi-agent
collaboration scenarios (§2b). HeMAC is no longer an evidence environment
(the Sep-2026 ledger entry records why) and its code is broken pending
removal. Each environment registers its own frozen protocol before hosting
experiments (§2). The paper's claims and minimum experiment set are in §1
and §4a (registered 2026-10).

## 1. Research Question

Two coupled questions, both mandatory for the project's claim:

> **RQ-U (utility):** Can heterogeneous agents with incompatible observation
> and action interfaces collaborate effectively through a shared,
> confidence-aware semantic world model (a shared KG)?

> **RQ-P (privacy):** *Without exposing the private observations from which
> that knowledge was derived.* — How can heterogeneous agents learn and share
> useful knowledge about their environment while the raw observations,
> trajectories, and action histories that produced the knowledge stay private
> to the contributing agent?

RQ-P is a hard requirement (the "federated" constraint: only semantic updates
are communicated), not a slogan. Its **mechanism is an open research thread**
(see §6) — this plan's protocol includes privacy *measurement* from the start,
so every experiment from here on is privacy-observable even while the solution
is unresolved.

### Sharpened research threads (2026-09, post HeMAC kill decision)

The HeMAC 100-episode ladder (§7) produced a structural diagnosis that
sharpens the research into three operative questions:

> **RQ-1 (actionable shareability):** What knowledge can be shared between
> heterogeneous agents such that it is *useful*, not merely expressible?
> A fact decomposes into (a) **expressible** — covered by the shared
> vocabulary, (b) **groundable** — the receiver can relate it to its own
> observation space, (c) **decision-relevant** — including it changes the
> receiver's action distribution. Shareable-but-ungroundable facts (the
> HeMAC failure: absolute zones shared with agents that only see clipped
> relative offsets) are waste; the measurable object is the
> **expressible × groundable × decision-relevant** ablation grid over
> knowledge-type × receiver-role.

> **RQ-2 (scale and contradiction):** How does a shared KG behave as it
> grows, and how should it resolve **contradicting, stale, and unreliable
> facts**? Currently conflicts are confidence-averaged (blended, not
> resolved); mechanisms in scope: recency weighting, source reliability,
> evidence counts, belief decay, contradiction detection. Requires an
> environment with a ground-truth oracle for retrieval scoring. AgentsNet
> gives an exact oracle (the true graph) with state advancing every round
> (sensor reports are naturally one round stale); τ² adds *organic*
> staleness, where the DB/device state changes outside the agents' control.

> **RQ-3 (relevance):** Which facts are relevant in the first place, and how
> is retrieval restricted to them? Operative definition: **a fact is relevant
> to agent A at time t if A's decision would change with it** (counterfactual
> fact ablation under a frozen policy). Relevance is also the selective
> sharing mechanism for RQ-P: minimal disclosure = share only decision-relevant
> facts. One question, utility and privacy payoffs.

Efficiency (fast extraction/decision layers, e.g. calibrated single-pass
decision engines for extraction scoring and bounded-output agents) is an
**enabling concern**, not a research question: it buys statistical power for
the experiments above, and is pursued only where it does not entangle the
knowledge-sharing variable.

### Paper claims (registered 2026-10)

The first paper sells the framework on three claims. Each has an experiment
that can fail (§4a).

1. **Sharing through the KG is needed.** Agents whose abilities are split
   cannot solve the task alone; sharing through the KG lets them.
2. **Privacy and communication efficiency.** Compared with sharing raw
   observations, the KG keeps most of the task success while sending fewer
   tokens and exposing less private content.
3. **A strict schema keeps what matters.** Forcing knowledge into a closed
   relation set stops agents sharing trivial content: compared with free-text
   notes at the same context budget, KG facts are more often useful and task
   success is not lower.

Not claimed in the first paper: confidence-aware fusion, conflict and
staleness handling at scale, cross-graph transfer, a formal privacy
guarantee. These stay as deferred hypotheses (§4b).

Before submission: check the closest published designs (shared-memory and
blackboard multi-agent LLM systems) and state how this setting differs. No
published method has yet been found that fits as a direct baseline; that
search is not done.

## 2. Frozen Protocol (principle)

Applies to every funded run below. A run that deviates is not comparable and
must be marked as such.

- **Per-environment registration**: before an environment hosts hypotheses,
  it registers a frozen protocol (config file, arms, seeds/pairing scheme,
  rounds/cycles or task count, LLM + temperature, primary/secondary metrics,
  statistical bar). The protocol is recorded in this document and in the run
  header; any change is a pipeline change → invalidates prior evidence.
- **Arms (registered 2026-10, env-agnostic)**: four arms, identical across
  environments so effects come from what is shared, not from the harness:
  1. **independent**: no sharing (floor).
  2. **raw sharing**: each client uploads its raw observations; agents
     retrieve from them (most information, most exposure, most tokens).
  3. **text notes**: each client uploads free-text notes it writes from its
     observations; agents retrieve them (the control for the schema).
  4. **kg**: each client uploads triples in the closed relation set
     (`ash/global_alignment/relations.py`); agents retrieve them.

  Arms 2 and 3 share one retriever; only what is stored differs. Arms 2-4
  get the **same retrieved-context budget** per decision (fixed tokens), and
  all arms get the same model, temperature, rounds and local epochs.
  kg + confidence is deferred, not an arm of the first paper.
- **Ruled out as arms**: direct agent-to-agent messages (breaks the
  federated constraint; raw sharing already plays the unlimited-sharing
  reference) and dumping the whole shared store into every prompt (not a
  fair use of text).
- **Cross-arm pairing**: same seed/task per round across arms so paired
  differences are the analysis unit (per-environment pairing scheme).
- **LLM**: fixed model/temperature for the whole run set; the serving backend
  (ollama/vllm) and any learned decision layer (e.g. a distilled fast agent)
  must be **pinned per arm** — no mid-arm backend switches.
- **Statistical bar**: pre-registered per hypothesis (§4) — no p-value theater;
  the bar is mean direction + consistent sign across paired units, with
  bootstrap/CI checks when N permits.
- **Results**: every run writes a machine-readable dump to `outputs/`; numbers
  are transcribed into the Results ledger (§7), not left in logs.

*Retired*: the HeMAC protocol (config `complex`, 5s × 10r × 60c orders/ep) —
superseded by the benchmark-scenario ladder (§7, Sep 2026) which killed HeMAC
as an evidence environment. Its ledger rows remain the historical record.

## 2b. Environment Portfolio (updated 2026-10)

What a paper environment must give: (1) heterogeneous agents whose action
spaces differ; (2) success that needs information only another agent holds;
(3) automatic scoring, ideally exact; (4) cheap enough for paired runs over
many tasks; (5) room for trivial content, so the schema claim (§1) can show.

| Environment | Agents | Scoring | Cost | Fits | Status |
|---|---|---|---|---|---|
| **AgentsNet vertex cover** (primary, controlled) | Scout (`inspect(node)`, sees the edges it inspected) and Committer (`set(node, Yes/No)`, sees answers and the score, no edges); one of each per graph; action budgets | Exact: upstream `get_score`, parity-checked by `experiments/check_agentsnet_parity.py` | Low: deterministic env, LLM calls only | (1)-(4); weak on (5): nearly all useful content is edges | Design agreed (`docs/VERTEX_COVER_ENV.md`); budget calibration next |
| **Collab-Overcooked** | Chef + assistant, asymmetric recipe and resource knowledge | Automatic task completion (from earlier notes; not re-checked in 2026-10) | Moderate: many LLM turns per episode | (1)-(3); (5) likely | Candidate |
| **τ²-bench (telecom)** | Agent-side DB/API tools vs user-side device tools | Exact: final DB/device state, pass^k | Moderate | (1)-(4); the user side is an LLM simulator in the benchmark, so making it a KG client changes the benchmark | Candidate |
| **AWS multi-agent collaboration scenarios** (arXiv 2412.05449) | Named specialist agents, each with its own tools; 3 domains x 30 scenarios | LLM judge over per-scenario assertions | High: judge calls per run, and tool backends must be built (none ship with it) | (1), (2), (5) strongly; (3) only through a judge | Candidate; most realistic, most expensive |

Noted, not candidates for the first paper: OpenSpiel cooperative games (text
or tensor observations, mostly identical action sets across players),
Level-Based Foraging, and HeMAC (killed as an evidence environment, §7).

Selection rule: vertex cover carries claims 1 and 2 with exact scoring. The
second environment must carry claim 3, where vertex cover is weak, so it is
chosen by (5) first and cost second. Decision pending.

Step 0 (§5) adds the truncation, results-dump, and privacy-audit
instrumentation that makes these metrics real; until then the protocol is a
target, not reality.

## 3. A Note on History

Pre-protocol evidence (2 seeds, smaller configs, pre-graph pipeline):
independent ≈ text ≈ kg ≈ kg+confidence, sharing ≥ independent but with
run-sized noise. Two lessons carried in: (a) truncation variance (a collision
kills a round's earning) dominates — survival must be separated from
earning; (b) nothing downstream is valid until sharing demonstrably beats
no-sharing at proper n. Superseded lessons from the Sep-2026 benchmark ladder
(§7): (c) **shareability ≠ actionability** — shared facts that receivers
cannot ground are waste; (d) environments without an oracle cannot score
retrieval quality, so conflict/scale mechanisms are untestable there.

## 4. Experiments

"Fix pipeline" = diagnose with extraction/retrieval trace, fix, re-run the
affected baselines, then retry the same experiment; never silently switch to
a different one.

### 4a. Paper experiment set (registered 2026-10)

One main table and one plot, on both paper environments. Every arm runs on
the same set of tasks (graphs or scenarios), paired across arms.

**Main table** (arms x environments). Columns:
- perfect-solve rate (primary): share of tasks with a perfect final score;
- mean final score;
- upload cost: tokens uploaded per client per round;
- context cost: retrieved-context tokens used per decision;
- leak rate: share of uploaded items carrying private content (§6);
- useful-fact share: share of shared items that are true and needed by the
  other agent (exact in vertex cover from the true graph; needs a judge in
  free-text environments).

**Plot**: score after every round, per arm. The harness computes it; agents
never see it unless their role does (only the vertex-cover Committer).

| Claim (§1) | Comparison | Decision rule |
|---|---|---|
| P1: sharing is needed | kg vs independent | kg perfect-solve rate higher; bootstrap CI of the paired difference excludes 0 |
| P2: privacy and efficiency | kg vs raw sharing | upload cost and leak rate lower (CI excludes 0) **and** perfect-solve rate within a set margin of raw sharing |
| P3: the schema keeps what matters | kg vs text notes | useful-fact share higher (CI excludes 0) **and** perfect-solve rate not lower by more than a set margin |

The P2 and P3 margins and the number of tasks are fixed after a pilot (about
10 tasks per arm, to estimate variance) and before the main runs; changing
them afterwards invalidates the runs. Statistics: paired by task, bootstrap
over tasks, sign consistency reported; no p-value theater.

Known risks, written down before running:
- P3 may not show in vertex cover (little trivial content to filter); the
  second environment carries it.
- In vertex cover the useful knowledge (edges) is itself observation, so the
  leak rate must count private content beyond the schema's facts, such as
  the Committer's score trajectory and either agent's action history (§6).
- The vertex-cover budget window may not exist; step 0 of
  `docs/VERTEX_COVER_ENV.md` decides that before anything else is built.

### 4b. Deferred hypotheses (not in the first paper)

The hypotheses below predate the 2026-10 registration. The former H0-v2
(sharing beats no-sharing) and H1-v2 (structure beats flat text) are
replaced by P1 and P3 above. H2, H3-v2, H3-scale and H4 are kept for later
work and are not run for the first paper. Each still follows claim, test,
decision rule, gate.

### H2 — Three-level memory (episodic / semantic / strategic) beats flat KG.
- **Claim** (two-sided): (a) *utility* — separating aggregated local experience
  into episodic (raw events), semantic (consolidated world model), and
  strategic (derived rules) levels beats a single mixed KG at equal total
  knowledge; (b) *privacy* — the level policy exposes less private content at
  equal utility (leveled memory is the privacy mechanism: raw episodic stays
  local, only consolidated knowledge is shared).
- **Test**: design doc first (store policies, consolidation cadence, context
  composition), then leveled-arm vs flat-KG-arm under the registered protocol.
- **Decision rule**: (a) leveled ≥ flat KG on primary metric (mean + paired
  signs); (b) leak audit / reconstruction (§6) strictly lower for the leveled arm.
- **Gate**: **pass** → H3. **fail** → the hierarchical claim dies; publish the
  negative, keep flat KG.
- **Where it lands**: after the first paper; not started until P1 and P3
  (§4a) are settled.

### H3-v2 — Confidence earns its keep under corruption *with an oracle*.
*Design doc: archived (2026-09-23) — the evolving-KG / consensus-alignment
design these mechanisms came from. Superseded by the prototype-grounded
aligner described in `docs/PROTOTYPE_ALIGNMENT.md`.*
- **Claim**: confidence-aware fusion (kg + confidence) degrades less than
  plain kg under noisy, contradictory, and **stale** facts — now with a
  ground-truth oracle to score degradation (τ²: stale account-side knowledge
  vs changed device state, at controlled injection rates).
- **Test**: inject corrupt facts (stale device-state claims, contradictions
  between agent-side and user-side views, unreliable-source facts) into both
  kg arms at matched rates; retrieval scored against the oracle.
- **Decision rule**: confidence arm's retrieval-quality drop < plain arm's,
  consistently, at matched corruption.
- **Gate**: **pass** → confidence is operational. **fail** → confidence stays
  neutral in clean runs → redesign or cut.

### H3-scale — KG growth mechanics (RQ-2's scale thread).
- **Claim**: retrieval discrimination degrades as the KG grows, and
  mechanisms (evidence counts, recency/belief decay, source reliability,
  contradiction resolution) restore it at bounded cost.
- **Test**: controlled growth curves (synthetic + live episodes) with oracle
  scoring; measure PPR discrimination and latency as KG size grows; then
  mechanism arms vs plain accumulate-everything.
- **Decision rule**: mechanism arms retain oracle-scored retrieval quality
  at graph sizes where the flat arm degrades, at acceptable communication cost.
- **Gate**: informs `kg-v3` design (forgetting/consolidation policies).

### H4 — The privacy-utility frontier (mechanism TBD, later).
- **Claim**: sharing policies trade utility against private-observation
  exposure; a frontier exists, and the leveled/privacy-aware policy sits on or
  near it.
- **Test**: adversary (LLM) given only what an agent shared reconstructs the
  agent's trajectory; accuracy (ground truth held in the sim). Sweep policies
  {attributed episodic, anonymized episodic, consolidated only,
  relevance-filtered (RQ-3), nothing} → plot primary metric vs reconstruction
  accuracy.
- **Gate**: informs §6 choice of the privacy mechanism.

### Open thread — is the relation frame symmetric? (undecided, exploration)
- **Status (2026-10)**: the frame now declares symmetry per relation
  (`symmetric` in `ash/global_alignment/relations.py`; only `CONNECTED_TO`
  is symmetric), but `aggregate` still fills one direction only. The
  relation names below (`HINDERS`) are from an older set.
- **Observation (as built)**: each relation `r` has one square matrix
  `G[r]` over slot pairs, accumulated in `aggregate` from a one-hot
  `E[s, o] = 1.0`. Only the observed direction is filled, so
  `G[r][i, j]` and `G[r][j, i]` are independent counts. Nothing in the
  code declares whether a relation is meant to be symmetric, and the
  strategic set (`REQUIRES`, `CAUSES`, `HINDERS`) does not obviously
  agree on the answer.
- **Why it matters**: storage is not neutral. A symmetric relation only
  ever fills one of two cells, so its evidence is split across the
  diagonal and the veto's one-directional support read under-counts it.
  Folding both directions would double the evidence per observation;
  asserting `G[r][i,j] + G[r][j,i] ≤ 1` would turn an accidental double
  count into a detectable inconsistency instead of silent noise.
- **Options**: (a) declare symmetry per relation in the frame and fold
  both directions on write; (b) declare antisymmetry and check the
  constraint as a contradiction signal; (c) leave directional and treat
  symmetry as out of scope, documented.
- **Gate**: decide before the relation set is frozen for the §4a runs — it is a
  protocol constant, so changing it later invalidates prior runs. Pairs
  with the missing decay policy (counts only ever increase), since both
  are needed before contradiction resolution can be specified.

## 5. Step 0 — instrumentation before any paper run (no conclusions yet)

1. **Vertex-cover environment** per `docs/VERTEX_COVER_ENV.md` (Scout and
   Committer, action budgets), starting with the budget calibration. Scoring
   parity with upstream is checked by `experiments/check_agentsnet_parity.py`
   (0 mismatches as of 2026-10). We borrow AgentsNet's tasks and scoring; we
   do not claim to reproduce the homogeneous benchmark.
2. **The four arms** (§2) behind one round function for `run_simulation`,
   with the same retrieved-context budget.
3. **Machine-readable results**: every run writes
   `outputs/results_<timestamp>.json` (arms x paired tasks x per-round
   metrics: score, upload tokens, context tokens, KG size), so the main
   table is scripted, not read from logs. Per-round KG state is logged with
   `log_kg=true` (`KGLog` in `ash/kg.py`, viewer `frontend/kg_viewer.html`).
4. **Leak audit** (privacy measurement, §6): per round, every uploaded item
   is checked against the uploading client's private content; logged per
   client per round.
5. **Useful-fact check**: per round, every shared item is checked against
   the true state (exact in vertex cover).

Deferred with §4b: counterfactual relevance hooks (RQ-3) and corruption or
loss injection (H3).

## 6. Privacy — Current Position (open thread)

- **Constraint (fixed)**: no raw observation, trajectory, or action history
  leaves a client; only semantic updates are communicated. Enforced
  architecturally today; will be *measured* by the Step-0 leak audit.
- **Paper leak measure (registered 2026-10)**: private content is defined
  per environment before runs: raw observation text, action history, and
  any private signal (in vertex cover: the Committer's score after each
  action, and the Scout's inspection order). Leak rate = share of uploaded
  items that contain any of it. It measures what is sent; it is not a
  privacy guarantee, so the paper claims less exposure, not formal privacy.
- **Mechanism (TBD)**: candidates — level-structured memory (raw episodic
  stays local; only consolidated, potentially anonymized semantic/strategic
  knowledge is shared; the H2 design makes this concrete), share-time
  anonymization (attribute stripping), selective sharing. Decided by H2(b)
  and H4 evidence, not by decree.
- **Threat model (TBD)**: who is the adversary — other agents (retrieved
  context), the server (all shared facts, honest-but-curious aggregator), or
  both. Default working assumption: both are in scope.

## 7. Results Ledger

Every funded run appends its numbers and the go/fix/kill decision here before
any next step starts. Empty until H0.

| Hypothesis | Evidence (protocol run) | Result | Decision |
|---|---|---|---|
| H0 — sharing beats no-sharing (HeMAC, FedE v2) | `outputs/protocol_fede_5s_10r_1789565488.json` vs `outputs/protocol_independent_5s_10r_1789567302.json` (5s × 10r, reused Sep-16 baselines) | FedE 2.00 vs independent 1.84 orders/ep (+0.16); Tier-1 synthetic gate PASS (+0.024 pooled cross MRR, re-run 2026-09-17) | go (latent transfer works; effect small) |
| H2 precursor — strategic lexicon (synthetic) | `scripts/test_lexicon_gate.py`, 5 seeds, disjoint verb sets | cross-private MRR 0.000 → 0.127 (FedE → FedE+lexicon); cross-shared 0.138 → 0.148; own 0.222 → 0.185 (consensus tax) | go: shared verb rows transfer strategy across disjoint vocabularies |
| H2-pilot — strategy + lexicon on HeMAC | `outputs/protocol_fede_5s_10r_1789660137.json` (5s × 10r × 60c, --strategy --share_lexicon, log `outputs/run_fede_strategy_lexicon.log`) | **2.46** orders/ep vs FedE 2.00 (+0.46) and independent 1.84; per-seed [3.40, 0.90, 4.80, 1.60, 1.60] vs baseline [1.80, 2.30, 1.40, 2.70, 1.80]; strategy triples confirmed in KGs (drone ~400 by round 0), fallbacks 0 | **inconclusive**: mean +0.46 but paired signs 2/5 (plan requires ≥4/5); seed 2 [10,11,13,10] outlier dominates the mean; LLM sampling (T=0.6) is a known variance source |
| Re-run at reduced T (protocol change per §9-2) | treatment: `--arm fede --strategy True --share_lexicon True`, baseline: `--arm fede`, both 10s × 10r × 120c, **T=0.2** (was 0.6); logs `outputs/run_strategy_lexicon_temp02.log`, `outputs/run_fede_temp02.log` | **PAUSED 3/10 seeds** (user request); checkpoint `outputs/protocol_fede_10s_10r_1789663762.json`: treatment per-seed means [2.70, 2.50, 3.70] (partial mean 2.97 — not comparable yet); baseline arm not started | *pending — resume both arms to completion before comparing* |
| Pipeline change per §9-2 — HeMAC benchmark scenario (non-protocol, 100 independent episodes/arm) | Scenario aligned to SoTA: `ash/configs/hemac/benchmark.json` (paper Tbl-2 easiest Complex Fleet 3q1o1p, rescue mode, POI speed 1.0 random-respawn [the HeMAC default speed-12 invalidates old dynamics], comm range 300, 500×500, random spawns/obstacles, 200-cycle episodes); agent layer reworked (per-decision dynamic typed schemas with collision/edge guards, honest stale/unknown situation text, strategy-level prompts); extractor upgrade (adaptive zones, `heading` conf-0.8, `carries`); reference arms re-run per §9-2 | 100 eps/arm, qwen2.5:7b T=0.6: LLM baseline 206.8 mean / 100 median (34% zero-eps); **FedE+lexicon 174.8 / 100 (33% zero-eps)**; references: repo `eval.py` sanity_check verbatim **245.2 / 150 (21% zeros)** > both LLM arms; paper Table-4 port 67.5 / 0 (56% zeros). Bootstrap median diff FedE−baseline 90% CI [−50, +50] = tie; consistent with LeRoy & Kolb (2512.08877): IPPO 125 ± 142, "very stochastic" | **kill: no measurable sharing effect on HeMAC.** Median tie, CI straddles 0; sharing arm not better than baseline; both below the repo's own heuristic. Structural diagnosis: drone observations are clipped relative offsets → most shareable facts (zones, absolute positions) are not actionable by their consumers; variance floor (collision lottery + stochastic respawns) dominates effect sizes at N=100. Env-A evidence value exhausted → evidence pivot to τ²-bench telecom (Env B, static dual-control) where shared facts are actionable; HeMAC retained only as a dynamics stress case |

## 8. Milestones

1. **M0-vc** Vertex-cover budget calibration. Stop and redesign if no budget
   leaves a lone Committer short while a Committer given the full edge list
   succeeds.
2. **M1-vc** Environment, readers, round function, the four arms, results
   dump, leak audit and useful-fact check (§5).
3. **M2** Pilot (about 10 graphs per arm); fix N and the P2/P3 margins;
   register the vertex-cover protocol here.
4. **M3** Main vertex-cover runs (P1, P2, P3); ledger entries.
5. **M4** Choose and register the second environment (§2b); port the four
   arms.
6. **M5** Main runs on the second environment; the paper's table and
   per-round plot.
7. **Later** Deferred hypotheses (§4b): confidence, conflict and scale, the
   privacy frontier.

## 9. Rules of Engagement

- No experiment result note → no next step/build. One hypothesis at a time.
- A pipeline change (extractor prompt, retrieval, config, LLM) invalidates
  prior evidence → re-run the affected baselines before comparing.
- Runs run in the background; a run is "complete" only when its numbers are in
  the ledger, not when it spools.