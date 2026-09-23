# Research Plan — Protocol, Hypotheses, and Decision Rules

This document is the **standing experiment plan** governing ASH's evaluation.
It exists to replace intuition-driven small runs ("a few seeds, decide by eye")
with the scientific method: one small, falsifiable hypothesis at a time, a
frozen measurement protocol, pre-registered decision rules, and a written
result note before any next step is built.

Scope: Environment A (HeMAC) is the current testbed; the plan generalizes to
Environment B later.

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

## 2. Frozen Protocol

Applies to every funded run below. A run that deviates is not comparable and
must be marked as such.

- **Config**: `ash/config_complex.json` (3 quadcopters, 1 observer, 1
  provisioner, 6 targets, obstacle field, shared world). Any config change is a
  pipeline change → invalidates prior evidence.
- **Arms (Axis 1 ladder)**: B0 independent · B2 text-only · B4 kg · B5
  kg + confidence (`python -m ash.compare --arms B0,B2,B4,B5`).
- **Seeds**: 5 (`0..4`), **paired across arms** — same seed ⇒ same shared world
  per round, so per-seed paired differences are the analysis unit.
- **Rounds × cycles**: 10 rounds × 60 cycles (config `max_cycles`). Longer when
  noise demands it (see §4, H1).
- **LLM**: fixed model/temperature for the whole run set (session 0.6, `qwen2.5:7b`).
- **Primary metric**: orders per episode (fleet), mean ± std over seeds.
- **Secondary metrics**: per-round truncation + orders per cycle survived,
  failed actions, communication cost (retrieval size, KG updates), KG size and
  kind distribution per round (drift, RQ5).
- **Statistical bar**: pre-registered per hypothesis (§4) — no p-value theater;
  the bar is mean direction + consistent sign across paired seeds.
- **Results**: every run writes a machine-readable dump to `outputs/`; numbers
  are transcribed into the Results ledger (§7), not left in logs.

Step 0 (§5) adds the truncation, results-dump, and privacy-audit
instrumentation that makes these metrics real; until then the protocol is a
target, not reality.

## 3. A Note on History

Pre-protocol evidence (2 seeds, smaller configs, pre-graph pipeline):
independent ≈ text ≈ kg ≈ kg+confidence, sharing ≥ independent but with
run-sized noise. Two lessons carried in: (a) truncation variance (a collision
kills a round's earning) dominates — survival must be separated from earning;
(b) nothing downstream is valid until sharing demonstrably beats no-sharing at
proper n. Hence H0 first.

## 4. Hypotheses (one at a time, in this order)

Each hypothesis has: claim → test → decision rule → gate. A hypothesis is
**not** a next step until the previous gate passes and its Result note is
written (§7). "Fix pipeline" = diagnose with extraction/retrieval trace, fix,
re-reun affected baselines, then retry the same hypothesis — never silently
change gears to a different hypothesis.

### H0 — Sharing beats no-sharing. *First hypothesis.*
- **Claim**: with the current pipeline, both sharing arms (text-only, kg)
  outperform independent agents on orders/ep.
- **Test**: full ladder, 5 seeds × 10 rounds × 60 cycles, paired by seed.
- **Decision rule**: passes iff the kg arm's mean orders/ep is higher than
  independent **and** ≥ 4 of 5 paired per-seed differences are positive (same
  sign test for text-only).
- **Gate**: **pass** → H1. **fail** → the pipeline is too weak to build on;
  fix the extraction/retrieval pipeline first (trace diagnosis), re-run H0.
  No new architecture (no PPR, no levels) before this passes.

### H1 — Semantic structure beats flat text.
- **Claim**: at matched knowledge, the graph-organized KG arms (kg, kg+confidence)
  beat shared free-text memory.
- **Test**: ladders above; if H0's noise warrants, raise to 10 rounds × 5 seeds
  at 100 cycles or more seeds.
- **Decision rule**: kg arms beat text-only on mean **and** ≥ 4/5 paired signs.
- **Gate**: **pass** → structure is load-bearing → build the HippoRAG
  mechanisms (synonymy edges + PPR retrieval, `kg-v2`), then **H1b**: kg-v2 >
  text-only (the strong control), not just kg-v1. **fail** → the KG stays a
  fact list at this scale; revisit structure work (or expand scale) before
  proceeding.

### H2 — Three-level memory (episodic / semantic / strategic) beats flat KG.
- **Claim** (two-sided): (a) *utility* — separating aggregated local experience
  into episodic (raw events), semantic (consolidated world model), and
  strategic (derived rules) levels beats a single mixed KG at equal total
  knowledge; (b) *privacy* — the level policy exposes less private content at
  equal utility (leveled memory is the privacy mechanism: raw episodic stays
  local, only consolidated knowledge is shared).
- **Test**: design doc first (store policies, consolidation cadence, context
  composition), then leveled-arm vs flat-KG-arm under the frozen protocol.
- **Decision rule**: (a) leveled ≥ flat KG on orders/ep (mean + paired signs);
  (b) leak audit / reconstruction (§6) strictly lower for the leveled arm.
- **Gate**: **pass** → H3. **fail** → the hierarchical claim dies; publish the
  negative, keep flat KG.
- **Where it lands**: this is the main build of the term; not started until H0
  and H1 are settled.

### H3 — Confidence earns its keep under corruption.
- **Claim**: confidence-aware fusion (B5) degrades less than plain kg (B4)
  under noisy, contradictory, and stale facts (Exp 5).
- **Test**: inject corrupt facts (targets respawn behind stale claims, wrong
  affordances, unreliable source) into both kg arms; compare degradation.
- **Decision rule**: B5's orders/ep drop < B4's drop, consistently across
  seeds, at matched injected corruption.
- **Gate**: **pass** → confidence is operational. **fail** → confidence stays
  neutral in clean runs and doesn't pay under noise → redesign or cut.

### H4 — The privacy-utility frontier (mechanism TBD, later).
- **Claim**: sharing policies trade utility against private-observation
  exposure; a frontier exists, and the leveled/privacy-aware policy sits on or
  near it.
- **Test**: adversary (LLM) given only what an agent shared reconstructs the
  agent's trajectory; accuracy (we hold ground truth in the sim). Sweep
  policies {attributed episodic, anonymized episodic, consolidated only,
  nothing} → plot orders/ep vs reconstruction accuracy.
- **Gate**: informs §6 choice of the privacy mechanism.

## 5. Step 0 — Instrumentation (no experimental conclusions yet)

Only after this is the protocol real:

1. **Truncation metrics**: `run_episode`/`run_federation` record per-round
   `truncated` and `orders_per_cycle_survived`, so survival separates from
   earning (the collision lottery currently dominates orders/ep).
2. **Machine-readable results**: `compare` writes
   `outputs/results_<timestamp>.json` — arms × seeds × per-round metrics —
   so analysis is scripted, not eyeballed from logs.
3. **Leak audit (privacy measurement)**: per round, every shared item is
   checked against the sharing client's raw transitions — no raw obs
   components, action values, or step-level traces may appear in shared
   content. Logged per client per round; a violation fails loudly (research
   surface, consistent with the no-silent-errors policy). This measures the
   constraint while the mechanism is still TBD.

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

1. **M0** Step-0 instrumentation (truncation metrics, results JSON, leak audit).
2. **M1** Run H0 (full ladder, 5 seeds × 10 rounds); write Result note.
   Decision gate → fix pipeline or proceed.
3. **M2** Run H1; if structure pays, build synonymy edges + PPR (`kg-v2`);
   run H1b. Write notes.
4. **M3** H2 design doc (levels, consolidation, privacy-by-construction);
   approval → build → run H2.
5. **M4** H3 corruption experiment (Exp 5).
6. **M5** Privacy mechanism design → H4 frontier sweep.

## 9. Rules of Engagement

- No experiment result note → no next step/build. One hypothesis at a time.
- A pipeline change (extractor prompt, retrieval, config, LLM) invalidates
  prior evidence → re-run the affected baselines before comparing.
- Runs run in the background; a run is "complete" only when its numbers are in
  the ledger, not when it spools.