# CLAUDE.md

This file provides persistent context for AI assistants working in this repository.

## Project Overview

**Action Space Heterogeneity in Federated Agentic Learning (codename: ASH)**

We investigate whether agents with fundamentally different action spaces, tasks, and data can share knowledge through a **federated Knowledge Graph (KG)**.

Key idea: each client extracts abstract knowledge triples `(subject, predicate, object, confidence)` from its own experience, shares only these triples (never raw data), and the server merges them into a shared global KG. Clients then query this KG and use the retrieved cross-domain knowledge to inform their local decisions.

## Core Documents

- **`RFC.md`** — the design document (motivation, related work, constraints, proposed solution, research questions). Start here.
- **`IMPLEMENTATION_PLAN.md`** — phased plan from environment setup through evaluation.

## Research Questions

1. Does sharing knowledge actually lead to better execution of local tasks?
2. Does semantic retrieval actually help for longer tasks or does it cause deterioration?
3. How much does the shared representation drift over time and how does that affect the overall task?

## Example Domain (Motivating Scenario)

A warehouse with three heterogeneous robot roles, each with a different action space but a shared goal (maximize orders fulfilled per hour):

| Robot | Actions | Observes |
|-------|---------|----------|
| Picker | grasp, release, scan_barcode | item weight, fragility, barcode |
| Transporter | move_to, stop, set_speed, route | layout, distance, obstacles, battery |
| Charger | charge, idle, check_battery | battery levels, charge rate, time-to-dead |

Knowledge transfers across roles: item fragility affects routing; routing affects battery drain; battery affects which orders can be taken.

Example shared triples:
```
(heavy_fragile_item, requires_care, slow_grasp, 0.85)
(heavy_fragile_item, requires_care, slow_route, 0.88)
(long_distance, increases, battery_drain, 0.91)
```

## Architecture (High-Level)

```
 Clients (Picker/Transporter/Charger)
   │  extract local triples from experience
   ▼
 Server
   │  dedup (cluster/LLM), conflict resolve, KG completion
   ▼
 Shared Global KG
   ▲
 Clients: structural pre-filter → RAG pull → inject into context
```

### Local KG Extraction
Each client derives triples from its experience (RL transitions or LLM transcripts). Schema anchored to the shared goal (items, zones, time, outcomes), not local objectives. No raw data/trajectories leave the client.

### Server Aggregation
- Deduplication: merge equivalent concepts across clients (e.g. `heavy_fragile` ↔ `fragile_heavy`) via clustering or LLM.
- Conflict resolution: weighted averaging of confidence.
- KG completion (optional): infer missing links.

### Client Usage (two-stage)
1. **Structural pre-filter**: keep only triples matching role-relevant entity types.
2. **RAG pull**: encode current state, retrieve top-k similar triples, inject into context.

### End-to-End Round
```
Round t:   local episodes → extract triples → send to server → merge/aggregate
Round t+1: query shared KG → retrieve top-k → inject context → act
```

## Constraints (from RFC)

- No raw data leaves the client (trajectories count as leakage).
- Each client has a different task, incompatible action spaces, possibly different data modalities and compute.
- Manual action-space unification is impractical / out of scope.

## Implementation Guidance

- **Environment**: HeMAC (heterogeneous action spaces, ready) or custom RWARE/TA-RWARE (matches RFC). Keep framework environment-agnostic.
- **Language**: Python, Gymnasium-style envs.
- **Tests**: `pytest` for unit tests; small focused tests; self-check `demo()`/`__main__` per non-trivial module.
- **Follow ponytail / minimalism**: prefer stdlib and already-installed deps over new libraries. Add libraries (e.g. FAISS, sentence-transformers) only when measurably needed.

## Open Decisions

- [ ] HeMAC vs. custom RWARE/TA-RWARE environment.
- [ ] RL-transition-based vs. LLM-based triple extraction (or both).
- [ ] Vector store: numpy cosine similarity vs. FAISS/Chroma.
- [ ] KG completion in scope for v1?
- [ ] Privacy formalism in scope for v1?

## Conventions

- **Triple schema**: `(subject, predicate, object, confidence)`.
- **Role config**: per-client entity-type filter keyed by role name (picker/transporter/charger).
- **Metrics**: orders/hour (primary), transfer accuracy, communication cost, privacy leakage.
