# Research Plan — Protocol, Hypotheses, and Decision Rules

This document is the **standing experiment plan** governing ASH's evaluation.
It exists to replace intuition-driven small runs ("a few seeds, decide by eye")
with the scientific method: one small, falsifiable hypothesis at a time, a
frozen measurement protocol, pre-registered decision rules, and a written
result note before any next step is built.

Scope: the evidence portfolio is **multi-environment**. The **heterogeneous
AgentsNet extension** (Environment C) is the primary evidence environment;
τ²-bench telecom (Environment B) follows later; HeMAC (Environment A) is
retained as the dynamics stress case (see §2b — the Sep-2026 ledger entry
records its kill as an evidence environment). Each environment registers its
own frozen protocol before hosting hypotheses (§2).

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

## 2. Frozen Protocol (principle)

Applies to every funded run below. A run that deviates is not comparable and
must be marked as such.

- **Per-environment registration**: before an environment hosts hypotheses,
  it registers a frozen protocol (config file, arms, seeds/pairing scheme,
  rounds/cycles or task count, LLM + temperature, primary/secondary metrics,
  statistical bar). The protocol is recorded in this document and in the run
  header; any change is a pipeline change → invalidates prior evidence.
- **Arms (Axis 1 ladder, env-agnostic)**: independent · text-only · kg ·
  kg + confidence — the consumer-facing ladder is identical across
  environments so effects are attributable to knowledge, not harness.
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

## 2b. Environment Portfolio

Requirement checklist derived from RQ-1..3: (1) an **actionability gradient**
— knowledge must convert to reward; (2) a **ground-truth oracle** for
retrieval scoring, with state that changes over time (staleness/contradiction
by design); (3) **information-gated success** — coordination demonstrably
matters; (4) **tunable heterogeneity** so sharing-vs-no-sharing is controlled.

| Environment | Heterogeneity source | Ground truth / oracle | Actionability gradient | Variance | Serves |
|---|---|---|---|---|---|
| **Heterogeneous AgentsNet** (primary) | **Role-partitioned nodes**: sensor / colorer / edge-owner / negotiator / voter / teller / relay — disjoint observation slices **and disjoint message schemas** per role | Exact: the true graph; state advances each round, so sensor reports are naturally stale by one round | High *by construction*: role partitioning makes any solution impossible without cross-role knowledge flow | Very low (deterministic; all-or-nothing network scoring; thousands of episodes cheap) | RQ-2, RQ-3 core (oracle-scored retrieval, counterfactual relevance at high N); RQ-1 (knowledge must cross role boundaries to matter) |
| τ²-bench telecom (secondary, later) | Dual-control: agent-side DB/API tools vs user-side device tools — disjoint interfaces over one state | Exact: DB + device simulator; state changes over a conversation (organic staleness outside agents' control) | High: Sierra et al. show ~25-pt pass¹ drop in dual-control vs solo | Low (deterministic env; LLM sampling only; pass^k metric) | RQ-1 (grounded, task-grounded facts in a natural-language workflow), organic staleness flavor of RQ-2 |
| τ² airline / retail | Same harness, different state structure + policies | Same oracle | High | Low | Cheap cross-domain test of the **task-agnostic** claim (RQ-1) |
| **Collab-Overcooked** (Env A2) | Chef + assistant, asymmetric recipe/task knowledge | Layout + pot/ingredient state observable | Strategic facts load-bearing | Moderate (turn-based, deterministic transitions) | RQ-1 (strategic knowledge in an LLM-native setting) |
| **Level-Based Foraging** (PettingZoo) | Heterogeneous foraging skill levels | Full-observability mode → exact oracle | Moderate: item access gated by capability | Very low (deterministic, discrete; thousands of episodes cheap) | RQ-2 at high N (growth curves, contradiction injection), RQ-3 counterfactual ablations |
| **HeMAC** (stress case only) | Embodied roles, comm gated by building proximity | None for retrieval quality; stochastic respawns | **Measured: near zero** — the repo heuristic beats informed LLM arms (§7) | Very high (±140-class) | Dynamics stress case; smoke-testing harness mechanics only |

Selection rule: an experiment's primary evidence comes from the environment
whose checklist row fits the question. **AgentsNet-het is the primary**: it
satisfies all four checklist items and is the only environment where
knowledge sharing is *structurally load-bearing* (role partitioning makes
cross-role fact flow necessary for any solution), with exact oracles and
cheap mass N for the counterfactual measurements RQ-3 requires. τ²-telecom
is the second binding (organic staleness + natural-language workflows) once
the AgentsNet extension is built.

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

## 4. Hypotheses (one at a time, in this order)

Each hypothesis has: claim → test → decision rule → gate. A hypothesis is
**not** a next step until the previous gate passes and its Result note is
written (§7). "Fix pipeline" = diagnose with extraction/retrieval trace, fix,
re-reun affected baselines, then retry the same hypothesis — never silently
change gears to a different hypothesis.

*Re-registered 2026-09 on the environment portfolio (§2b) after the HeMAC
kill decision. Primary binding: the **heterogeneous AgentsNet extension**
(§2b) — role-partitioned nodes with disjoint observation slices and message
schemas; the published benchmark is homogeneous, so the extension (and its
frozen protocol) is designed and registered before H0-v2 runs. τ²-telecom
binding follows (organic staleness + natural-language workflows).*

### H0-v2 — Sharing beats no-sharing where facts are actionable. *First hypothesis.*
- **Claim**: in an information-partitioned agent network (heterogeneous
  AgentsNet, role-partitioned nodes), shared-kg arms outperform independent
  agents on network-level task success (all-or-nothing correctness), with
  paired graph/task seeds as the analysis unit.
- **Test**: ladder on the AgentsNet-het extension (sensor/actuator role
  partitioning), paired by graph seed, N sized for CI exclusion of 0
  (deterministic rounds → thousands of paired units are cheap).
- **Decision rule**: kg arm's network success rate higher than independent,
  sign consistency across paired units, bootstrap CI of the difference
  excluding 0.
- **Gate**: **pass** → H1. **fail** → trace-diagnose extraction/retrieval,
  fix, re-run. No new architecture before this passes.

### H1-v2 — Semantic structure beats flat text (carried from v1).
- **Claim**: at matched knowledge, graph-organized KG arms beat shared
  free-text memory.
- **Test**: same ladder, τ² telecom; scale up rounds/tasks if CI demands.
- **Decision rule**: kg arms beat text-only on mean + paired signs.
- **Gate**: **pass** → structure is load-bearing → build HippoRAG mechanisms
  (synonymy edges + PPR, `kg-v2`), then **H1b**: kg-v2 > text-only.
  **fail** → the KG stays a fact list at this scale; revisit structure work
  before proceeding.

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
- **Where it lands**: main build of the term; not started until H0-v2 and
  H1-v2 are settled.

### H3-v2 — Confidence earns its keep under corruption *with an oracle*.
*Design doc: `docs/kg_v3_design.md` (2026-09-23) — the evolving-KG /
consensus-alignment design this hypothesis's mechanisms live in.*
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

## 5. Step 0 — AgentsNet-het instrumentation (no experimental conclusions yet)

Only after this is the extension real:

1. **Heterogeneous harness extension**: role partitioning over the AgentsNet
   node graph (sensor / actuator / relay types), per-role observation slices
   and disjoint JSON message schemas, validated against the vanilla
   homogeneous benchmark (the extension must not break the published task
   semantics).
2. **Oracle-scored retrieval**: per round, every injected fact is checked
   against the true graph state — precision of injected knowledge is a
   first-class metric; staleness = facts lagging the round by ≥1.
3. **Counterfactual relevance hooks**: re-decide with/without a given
   injected fact under a frozen policy; record Δdecision per fact (RQ-3).
4. **Machine-readable results**: every run writes
   `outputs/results_<timestamp>.json` — arms × paired graphs × per-round
   metrics (network success, message volume, KG size/registry growth) —
   so analysis is scripted, not eyeballed from logs.
5. **Leak audit (privacy measurement)**: per round, every shared item is
   checked against the sharing client's raw local view — no raw neighbor
   observations or message transcripts may appear in shared content.
   Logged per client per round; a violation fails loudly.
6. **Growth/contradiction hooks**: controlled message-corruption and loss
   injection at chosen rates, plus KG-size telemetry, for RQ-2 without
   re-plumbing.

## 6. Privacy — Current Position (open thread)

- **Constraint (fixed)**: no raw observation, trajectory, or action history
  leaves a client; only semantic updates are communicated. Enforced
  architecturally today; will be *measured* by the Step-0 leak audit.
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

1. **M0-het** Heterogeneous AgentsNet extension + instrumentation per §5
   (role partitioning, oracle scoring, counterfactual hooks, corruption
   injection, leak audit).
2. **M1-het** Register the AgentsNet-het frozen protocol; run H0-v2 (full
   ladder, paired graphs); write Result note. Gate → fix or proceed.
3. **M2'** Run H1-v2; if structure pays, build `kg-v2` (synonymy edges + PPR);
   run H1b. Write notes.
4. **M3** H2 design doc (levels, consolidation, privacy-by-construction);
   approval → build → run H2.
5. **M4** H3-v2 corruption/staleness (AgentsNet-het message corruption +
   τ² organic staleness) and H3-scale growth curves (AgentsNet-het or LBF).
6. **M5** Privacy mechanism design → H4 frontier sweep.
7. **M6'** Register the τ² telecom protocol; port the ladder (M0'/M1' shape)
   — cross-environment replication of H0-v2/H1-v2.
8. **M7** Cross-domain generalization (τ² airline/retail, optional
   Collab-Overcooked arm) for the task-agnostic claim (RQ-1).

## 9. Rules of Engagement

- No experiment result note → no next step/build. One hypothesis at a time.
- A pipeline change (extractor prompt, retrieval, config, LLM) invalidates
  prior evidence → re-run the affected baselines before comparing.
- Runs run in the background; a run is "complete" only when its numbers are in
  the ledger, not when it spools.