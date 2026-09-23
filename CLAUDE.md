# CLAUDE.md

This file provides persistent context for AI assistants working in this repository.

## Project Overview

**Semantic Knowledge Sharing for Heterogeneous LLM Agent Collaboration (codename: ASH)**

We investigate whether LLM agents with fundamentally different roles, capabilities, observations, and action/tool interfaces can collaborate through a **shared, confidence-aware semantic world model** (a Knowledge Graph), instead of sharing policies, parameters, or raw observations.

Key idea: each agent converts its private experience into abstract knowledge triples `(subject, predicate, object, confidence)`, contributes only these triples to a shared KG (never raw data — this is the "federated" constraint), and later retrieves only the *relevant* subgraph for its current situation to inform its decisions.

The KG is a **shared semantic workspace / world model**, not a communication format. The communication interface is decoupled from the agents' capabilities: an Observer never needs to know how to fly; a Quadcopter never needs to know how to provision supplies.

**Central hypothesis**: heterogeneous LLM agents can coordinate effectively by communicating through a shared, confidence-aware semantic world model, even when their observation spaces, capabilities, and action interfaces are incompatible.

Note on terminology: "federated" describes the *privacy constraints* (local trajectories stay private, only semantic updates are communicated), not a federated-learning training formulation. Do not make "federated learning" the central claim.

## Core Documents

- **`docs/heterogeneous_llm_agent_collaboration_research_direction.md`** — the research direction (framing, novelty argument, baselines, experiments). Start here.
- **`docs/RESEARCH_PLAN.md`** — the governing experiment protocol: frozen config/seeds/metrics, pre-registered hypotheses H0–H4 with decision rules, results ledger, privacy position. No run counts as evidence until its numbers are there.
- **`docs/IMPLEMENTATION_PLAN.md`** — phased plan with current progress.
- **`docs/RFC.md`** — the original design document (superseded in framing by the research direction doc; kept for the warehouse scenario and constraints).

## Research Questions

**Central question**: Can confidence-aware semantic knowledge sharing provide an action-space-independent coordination interface for heterogeneous LLM agents?

Research constraint (RQ-P): this must hold **without exposing the private
observations from which shared knowledge was derived** — raw observations,
trajectories, and action histories never leave a client. Mechanism and threat
model are open (see `docs/RESEARCH_PLAN.md` §6); compliance is measured from
Step 0 onward, not assumed.

Sub-questions (fold in the original RQs):

1. Does shared knowledge actually improve collaboration over independent agents? (→ Experiment 1)
2. Does the gain come from semantic organization/retrieval rather than just more information? (→ Experiment 2)
3. Does query-driven retrieval help on long tasks, or cause deterioration? (→ Experiment 2 / retrieval ablations)
4. Does confidence-aware fusion make coordination robust to noisy, conflicting, and stale facts? (→ Experiment 5)
5. How much does the shared representation drift over time, and how does that affect the task? (→ tracked across all experiments)
6. Which knowledge types (environmental / strategic / historical / social) drive the gains, and does the mix shift across environments? (→ Axis 2 ablations)

## Environments

Three settings share ONE semantic collaboration architecture; only the execution mechanism changes. The evidence-environment portfolio and selection rules live in `docs/RESEARCH_PLAN.md` §2b (updated 2026-09).

### Environment C — Networked coordination (heterogeneous AgentsNet, primary)

Role-partitioned agents on the AgentsNet graph tasks (sensor / colorer /
edge-owner / negotiator / voter / teller / relay): disjoint observation
slices **and** disjoint message schemas per role; neighbor-only
communication; all-or-nothing network scoring with an exact oracle. Role
partitioning makes cross-role knowledge sharing necessary for any solution —
the KG is the bridge by construction. Built as an extension of AgentsNet
(Grötschla et al., arXiv 2507.08616); the published benchmark is homogeneous
— the extension is ours (plan M0-het).

### Environment A — Embodied sequential execution (HeMAC; dynamics stress case)

Retained for dynamics stress-testing and harness smoke checks; demoted as an
evidence environment by the Sep-2026 ledger decision (no actionability
gradient — the repo heuristic beats informed LLM arms; no retrieval oracle).

Actual prototype roles, each with its own action space:

| Robot | Actions (semantic) | Observes |
|-------|--------------------|----------|
| Observer | turn_right, turn_left, go_straight | FOV target detections, heading, position |
| Drone (quadcopter) | fly_toward_goal, fly_to_base, cruise, charge, hover | goal offset, battery, base offset, obstacle clearances, other drones |
| Provisioner | stay, go_right, go_up, go_left, go_down | communicated goal, closest drone offset, road directions |

Cross-role causality: observer detection → drone goal; drone routing → battery drain; provisioner charging → drone endurance.

### Environment B — LLM planning / tool use (later, second binding)

Candidates (replacing the original disaster-response sketch, kept as fallback):
- **tau2-bench telecom (dual-control)**: two LLM agents with disjoint tool
  interfaces (agent-side account/DB tools vs user-side device tools) coordinating
  through the KG — the benchmark's dual-control split *is* our heterogeneous premise.
  Organic staleness (DB/device state changes outside agent control) gives the
  τ² flavor of RQ-2; bound after the AgentsNet-het line is established.
- **Collab-Overcooked** (Env A2, simulated axis): chef+assistant, resource isolation
  + asymmetric task knowledge — strategic knowledge sharing is load-bearing there.

Joint task pattern: locate/diagnose → determine required action → coordinate
execution across incompatible interfaces. No RL. See research direction doc §9-10 and the plan's Phase 7.

## Architecture (High-Level)

```
                 Shared Semantic World Model (KG)
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
    Observer           Quadcopter        Provisioner
        │                  │                  │
  perceive()            fly()            deliver()
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
                  query-driven retrieval
                           │
                   Agent-specific LLM
                           │
                    Action / tool call
```

### Local Extraction
Each agent distils its experience (transitions or transcripts) into triples anchored to the shared-goal schema (targets, areas, battery, outcomes). No raw data/trajectories leave the agent. A junk guard drops agent-name echoes, self-loops, and zero-confidence facts.

### Server Aggregation
- Deduplication: exact-key matching now; semantic clustering / LLM merging later.
- Conflict resolution: confidence averaging now; confidence-weighted fusion, source reliability, stale-fact detection, and belief updates are the research frontier (confidence is a first-class component, not metadata).

### Client Usage — query-driven, NOT a prompt dump
The KG must be **operational**: the agent (LLM) generates a query from its current situation, retrieves the relevant subgraph, and only that enters its context. Current prototype uses crude token-overlap + top-k injection (proof of concept); upgrading to query-driven retrieval is a planned phase.

### End-to-End Round
```
Round t:   episodes → extract triples → send to server → merge/aggregate
Round t+1: generate query → retrieve relevant subgraph → inject → act
```

## Constraints

- No raw data leaves the agent (trajectories count as leakage). Only semantic updates are communicated.
- Agents have different tasks/roles, incompatible action or tool interfaces, possibly different data modalities and compute.
- Manual action-space unification is impractical / out of scope.
- The shared artifact is knowledge, not a common policy.

## Baselines / Ablation Arms (MARL as reference points only)

Two ablation axes (see "Ablation Study Design" in the implementation plan):

**Axis 1 — representation ladder**: **independent** (no sharing, reference) → **text only** (free-text memory, B2) → **kg** (triples, confidence stripped, B4) → **kg + confidence** (proposed: confidence used operationally for retrieval ranking, injection order, weighted fusion — not a printed number). Plain kg may collapse into text only while the KG is small — that isolates when structure starts to pay; the no-confidence arm is the control that makes confidence's contribution measurable.

**Axis 2 — knowledge type** (within the KG arms): triples carry a `kind` derived from predicates (per-env predicate→kind maps in the adapters) — **environmental** (stable task structure: world, rules, affordances), **strategic** (how-to advice: recommends/avoids/requires_first), **historical** (episodic events/outcomes: yields/costs), **social** (about other agents: capabilities, states, beliefs — e.g. `(provisioner, enables, drone_recharge)`). Injected with `[kind]` prefixes; type-ablation arms filter by kind (`--kinds`). The taxonomy is provisional until it survives Collab-Overcooked and tau2-telecom.

- Reference points (not direct competitors): IPPO / MAPPO / QMIX / heterogeneous federated RL.

## Implementation Guidance

- **Environments**: **Environment C — heterogeneous AgentsNet (primary, `ash/agentsnet/` package, M0-het build pending)**; HeMAC (Environment A) retained as dynamics stress case in the `ash/hemac/` package. **`main.py` is global** (`ash/main.py`, `python -m ash.main --env hemac|agentsnet`) — per-environment config lives in `ash/configs/<env>/`. **Environment-package naming convention (uniform across datasets)**: `env.py` (adapter/machinery), `runner.py` (protocol runner), `tasks/` subpackage only when the benchmark has multiple tasks (AgentsNet: coloring.py, ...; HeMAC has a single task family → no tasks/), plus env-specific extras (HeMAC: `agent.py`, `strategy.py`). Framework modules depend only on `ash/knowledge.py` (KG core), `ash/llm_providers/`, and injected callables. The FedE method (retained baseline arm) lives in the top-level `fede/` package; `ash/fl/*` and `ash/extractor.py`/`ash/strategy.py` are unpickle-compatibility shims only. A new env = a new package following the same convention; register its frozen protocol in `ash/configs/<env>/` before runs (RESEARCH_PLAN §2).
- **Language**: Python, Gymnasium/PettingZoo-style envs.
- **Checks**: self-check `demo()`/`__main__` per non-trivial module (per ponytail convention); `pytest` only if a suite is explicitly requested.
- **Follow ponytail / minimalism**: prefer stdlib and already-installed deps over new libraries. Add libraries (e.g. FAISS, sentence-transformers) only when measurably needed.

## Open Decisions

- [x] Environment A: HeMAC (decided).
- [x] Extraction: LLM-based with rule-based fallback (decided).
- [ ] Ablation arms settled: keep the no-confidence kg arm as the confidence-control, or drop it? (design doc first, code after)
- [ ] Query formulation for retrieval: LLM-generated query vs. observation-derived tokens vs. embeddings.
- [ ] Vector store: numpy cosine similarity vs. FAISS/Chroma (only when measurably needed).
- [ ] Semantic dedup: clustering vs. LLM-based merging of equivalent concepts.
- [ ] Confidence mechanisms in scope: source reliability, stale-fact detection, temporal decay — which first?
- [ ] KG completion in scope? (deferred so far)
- [ ] Privacy formalism beyond "no raw data leaves the client"? **Active** — see `docs/RESEARCH_PLAN.md` §6 (mechanism/threat model TBD; leak audit measures compliance from Step 0).
- [x] Environment strategy: AgentsNet-het primary (Environment C), τ²-telecom second binding (Environment B), HeMAC stress case (see RESEARCH_PLAN §2b + ledger)

## Conventions

- **Triple schema**: `(subject, predicate, object, confidence)`.
- **Role semantics**: per-role named observation fields + named action menus, keyed by role name (observer/drone/provisioner) in `ash/hemac/env.py`.
- **Metrics**: task completion = **orders per episode** (primary env A; integer count of found/delivered targets), failed actions, communication cost (bytes, messages, LLM calls, tokens, KG updates, retrieval size), robustness under noisy/conflicting facts.
