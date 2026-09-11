# Implementation Plan — Semantic Knowledge Sharing for Heterogeneous LLM Agent Collaboration

## TL;DR

Build a system where heterogeneous LLM agents (different roles, observations, action/tool interfaces) convert private experience into confidence-aware knowledge triples, share them into one **shared semantic world model** (KG), and act on *query-driven retrieval* of the relevant subgraph — never raw data. Evaluate whether this shared semantic interface coordinates agents whose observation/action spaces are incompatible (HeMAC, Environment A), then repeat in a non-RL planning/tool-use setting (Environment B) to show the method is execution-paradigm-agnostic. "Federated" describes the privacy constraint (no raw data leaves an agent), not a federated-learning training claim.

Framing and novelty argument: `docs/heterogeneous_llm_agent_collaboration_research_direction.md`.
Experiments are governed by `docs/RESEARCH_PLAN.md` (frozen protocol, pre-registered hypotheses H0–H4, decision rules, results ledger) — no run counts as evidence until its numbers are in that ledger.

## Research Questions

**Central question**: Can confidence-aware semantic knowledge sharing provide an action-space-independent coordination interface for heterogeneous LLM agents?

Sub-questions:

1. Does shared knowledge improve collaboration over independent agents? (Exp 1)
2. Does the gain come from semantic organization/retrieval rather than more information? (Exp 2)
3. Does query-driven retrieval help on long tasks, or cause deterioration? (Exp 2 / retrieval ablations)
4. Does confidence-aware fusion make coordination robust to noisy, conflicting, stale facts? (Exp 5)
5. How much does the shared representation drift over time, and how does that affect the task? (tracked across experiments)

## Architecture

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

Communication is decoupled from capability: an Observer never needs to know how to fly. Only the execution mechanism differs between environments:

```
                     Shared Semantic KG
                             │
              ┌──────────────┴──────────────┐
              │                             │
        RL / Embodied                  Planning /
          Execution                    Tool Use
              │                             │
     HeMAC environment              Task environment
```

### Local Extraction
Transitions or transcripts → triples `(subject, predicate, object, confidence)` anchored to the shared-goal schema (targets, areas, battery, outcomes). LLM-based with rule-based fallback; junk guard drops agent-name echoes, self-loops, and zero-confidence facts. No raw data leaves the agent.

### Server Aggregation
- Deduplication: exact `(s,p,o)` key matching (implemented); semantic clustering / LLM merging of equivalent concepts (open).
- Conflict resolution: confidence averaging (implemented); confidence-weighted fusion, source reliability, stale-fact detection, belief updates (research frontier — confidence is first-class, not metadata).

### Client Usage — query-driven, NOT a prompt dump
The agent LLM generates a query from its current situation; only the relevant subgraph enters its context. Current prototype: token-overlap top-k + prompt injection (proof of concept; to be replaced).

### End-to-End Round
```
Round t:   episodes → extract triples → send to server → merge/aggregate
Round t+1: generate query → retrieve relevant subgraph → inject → act
```

## Environments

### Environment A — HeMAC (primary, in use)
Embodied sequential execution; one shared world, one client per agent (`SimClient` over a single env). Roles: observer (Discrete(5): turn/straight), drone (Box(3): velocity offsets + charge flag), provisioner (Discrete(5): road directions). Cross-role causality: observer detection → drone goal; drone routing → battery drain; provisioner charging → drone endurance. Primary metric: orders per episode.

### Environment B — LLM planning / tool use (planned, Phase 7)
Candidates under evaluation (replacing the original disaster-response sketch, which remains a fallback):
- **tau2-bench telecom (dual-control), adapted**: two LLM agents with disjoint
  tool interfaces (agent-side account/DB tools vs user-side device tools) coordinating
  through the KG; `pass^k`-style reliability metrics; policy knowledge base included.
- **Collab-Overcooked**: chef+assistant on a grid kitchen; resource isolation +
  asymmetric task knowledge; process-oriented collaboration metrics.

Joint structure is unchanged: locate/diagnose → determine required action →
coordinate execution across incompatible interfaces. No RL — the same KG
architecture coordinates plans and tool calls. Exact task/eval design: open decision.

## Implementation Phases

### Phase 0: Environment & Baselines (Foundation) — DONE
- [x] HeMAC wired behind the env-agnostic `AgentEnv` interface.
- [x] Independent per-role execution (no sharing) → scripted/random/LLM baselines.
- [x] Primary metric (orders per episode) recorded; `--mode baseline` CLI.

### Phase 1: Triple Extraction (Local KG) — DONE
- [x] Rule-based extraction from transitions (fallback).
- [x] LLM-based extraction from transcripts (primary), with junk guard (agent-echo, self-loops, conf ≤ 0).
- [x] Per-client local KG storage.

### Phase 2: Server Aggregation (Shared KG) — MOSTLY DONE
- [x] Collect + deduplicate by exact `(s,p,o)` key.
- [x] Conflict resolution: confidence averaging.
- [ ] Semantic clustering / LLM-based merging of equivalent concepts (`heavy_fragile` ↔ `fragile_heavy`).

### Phase 3: Query-Driven Retrieval (RAG) — PARTIAL (proof of concept only)
- [x] Crude token-overlap top-k serve + context injection (stand-in; a reviewer would call this "shared textual memory with extra structure").
- [ ] **Replace with query-driven retrieval**: agent LLM generates a query from its current situation → relevant subgraph only. (Doc §5 — the main architectural upgrade.)
- [ ] Retrieval ablations: filter-only vs RAG-only vs both; top-k sweep. (Exp 2)

### Phase 4: Full Sharing Loop — DONE
- [x] Multi-round loop: episode → extract → aggregate → retrieve → act (`--mode fed`).
- [x] Per-round trace: shared KG, injected contexts, action histograms (`--trace`), run logs to `outputs/`.
- [ ] Partial participation (not all clients share every round).

### Phase 5: Evaluation — Baseline Ladder & Experiments 1/2 — PARTIAL
- [x] **B0** Independent agents (`run_baseline`; wired into the comparison harness).
- [x] **B2** Shared textual memory (same knowledge flattened to notes; `TextMemoryServer`).
- [x] **B4** KG without confidence (structure kept, uncertainty stripped at serve time; `NoConfidenceServer`).
- [x] **B5** KG + confidence (proposed method; `SimServer`).
- [x] Multi-seed comparison harness: `python -m ash.compare --arms ... --seeds ... --rounds ...` → one table, logged to `outputs/`.
- [ ] Exp 1: run the ladder with LLM policies at proper scale; task completion, failed actions, reward.
- [ ] Exp 2: does the gain come from semantic organization/retrieval, not extra information?
- [ ] Exp 6 (fold in): communication cost — bytes/messages, LLM calls, tokens, KG updates, retrieval size.
- [ ] Per-round KG drift tracking (RQ5).
- MARL (IPPO/MAPPO/QMIX, heterogeneous federated RL): reference points only, not direct competitors.

## Ablation Study Design (the two axes)

Two orthogonal axes structure the ablation studies. Code changes follow only
after the design here is settled (see "Implementation steps" at the end).

### Axis 1 — Knowledge representation (what structure to share)

Ladder, all with LLM agents on identical seeded episodes:

| Arm | Shared artifact | What it isolates |
|-----|----------------|------------------|
| independent | nothing | value of collaboration itself |
| **text only** | free-text memory notes (B2) | is *structure* needed, or is shared text enough? |
| **kg** | triples, confidence stripped (B4) | does graph organization beat flat text? |
| **kg + confidence** | triples + confidence used operationally (B5, proposed) | does *uncertainty representation* matter? |

`kg + confidence` must earn its name — confidence has to do real work, not
appear as a printed number. Operational uses to implement:

1. **Retrieval ranking**: rank candidates by (token-overlap, then confidence) — high-confidence facts win ties and top-k slots.
2. **Injection order**: sort retrieved context by confidence descending — LLMs weight earlier context more, so ordering is a mechanism.
3. **Conflict fusion**: confidence-weighted merge (replacing the plain mean) when the same `(s,p,o)` arrives from multiple clients.

Note (RQ, honest framing): plain `kg` may collapse into `text only` while the
KG is small — that is a *finding*, not a failure; it isolates exactly when
structure starts to pay. The no-confidence arm is kept as the control that
makes the confidence contribution measurable.

### Axis 2 — Knowledge type (what content to share)

Triples are tagged with a **kind**, derived mechanically per environment from
the predicate (plus a role-membership rule for social facts; each env adapter
supplies its own predicate→kind map over this shared frame — no model-output
format change):

| Kind | Definition | Predicates | Examples (HeMAC / Overcooked / tau2) |
|------|-----------|-----------|---------------------------------------|
| **environmental** | stable task structure — world, rules, affordances | requires, increases, reduces, enables, causes | obstacle layout / synthesis tables / DB schema + domain policies |
| **strategic** | how-to advice: what to do/avoid in a situation | recommends, avoids, requires_first | "low battery → return to base" / "chop before the pot" / "diagnose before toggling" |
| **historical** | episodic records: what happened, where, outcome | yields, costs, event facts | targets found where / orders completed / "user already reset the router" |
| **social** | about other agents: capabilities, states, beliefs | can, knows, believes, carries (role-member subjects/objects) | provisioner enables recharge / "Alice knows the recipe" / "only the user can toggle the device" |

Design notes:
- **Mechanical kind rule**: facts *about an agent* (capability/state/belief
  predicates) → social; situation→action mappings → strategic; events with
  outcomes → historical; everything else → environmental. Precedence:
  social beats strategic beats historical beats environmental when a triple
  qualifies for several.
- The taxonomy is **provisional** — it must survive a second, non-RL task
  before we claim generality. Candidate second environments:
  **Collab-Overcooked** (EMNLP 2025; grid kitchen, chef+assistant with
  resource isolation and asymmetric task knowledge — simulated/sequential,
  same axis as HeMAC) and **tau2-bench telecom** (dual-control Dec-POMDP:
  agent-side DB tools vs user-side device tools — our heterogeneous-interface
  premise, adapted by making both sides LLM agents). Stress test result so
  far: the environmental/strategic/historical kinds hold for simulated
  execution tasks (HeMAC, Collab-Overcooked) with content swapped;
  dialogue/tool-use tasks (tau2) surface policy knowledge (folded into
  environmental as task rules) and demand the **social** kind (capability
  split, user beliefs) — hence four kinds, with social kept only if the
  cross-task ablations confirm it earns its place.
- Injected context is annotated with `[kind]` prefixes so the LLM can weigh
  facts vs advice vs history; the extractor prompt elicits each type
  (historical needs explicit prompting: "record where things happened and
  what the outcome was").
- Historical is the type that changes every round → it is the main subject of
  drift tracking (RQ5).

Type-ablation arms (within the KG arms): share only environmental / only
strategic / only historical / only social / all — wired as a `--kinds` filter
on retrieval.

### Experiment protocol (both axes)

Runs are governed by the frozen protocol in `docs/RESEARCH_PLAN.md` — config,
seeds (5, paired), rounds/cycles, metrics, and pre-registered decision rules.
Every result lands in that doc's ledger before the next step starts.

- **Runs**: N seeds × R rounds per arm; the deterministic-seeding fix makes
  rounds comparable (same map per round; only policy sampling and KG growth vary).
- **Metrics**: primary = orders/ep (mean ± std over seeds); secondary = failed
  actions (penalty events), KG size per round, context size, kind distribution
  of shared/injected knowledge (feeds drift tracking).
- **Communication cost** (Exp 6, folded in): bytes per shared item, retrieval
  size, LLM calls per decision — text notes vs triples make this axis concrete.
- **Hypotheses**: (H1) text ≈ kg at small KG size; (H2) kg+confidence > kg once
  the KG outgrows top-k and conflicting facts accumulate; (H3) strategic +
  environmental types dominate on HeMAC; historical grows with round count and
  matters more in the planning task.

### Implementation steps (after design sign-off)

- [ ] `Triple.kind` derived from predicate at parse time; `KGExtractor` prompt elicits historical events explicitly.
- [ ] Confidence operational in the KG+confidence arm: ranking, injection order, weighted fusion.
- [ ] `--kinds` filter in `compare` (e.g. `--kinds environmental,strategic`) for type ablations.
- [ ] Context injection annotated with `[kind]` prefixes.

### Phase 6: Confidence as First-Class (Belief Mechanisms)
- [x] Confidence used operationally: retrieval ranking, injection order, weighted fusion (promoted here from "confidence as first-class").
- [ ] Conflict/contradiction resolution; stale-fact detection.
- [ ] Source reliability; temporal knowledge; belief updates.
- [ ] Exp 5: inject noisy/contradictory/stale facts and unreliable agents → does confidence-aware fusion preserve robustness?
- [ ] Exp 4 (if in scope): partial observability / sensor noise → does semantic sharing become more valuable as local observation degrades?

### Phase 7: Environment B — Planning / Tool Use (non-RL)
- [ ] Candidate: **tau2-bench telecom dual-control** adapted for heterogeneous
  agents — two LLM agents with disjoint tool interfaces (agent-side account/DB
  tools vs user-side device tools) coordinating through the shared KG; the
  user-side simulator becomes a second agent. Brings pass^k-style reliability
  metrics and a built-in policy-procedure knowledge base.
- [ ] Alternative/complementary (Env A2, simulated axis): **Collab-Overcooked** —
  chef+assistant, resource isolation + asymmetric task knowledge (strategic
  knowledge sharing is the load-bearing dependency); process metrics
  (initiate/respond collaboration) complement orders/ep.
- [ ] Same semantic collaboration architecture; only the execution mechanism changes.
- [ ] Two-environment evaluation: show the method is orthogonal to the execution paradigm (Doc §9-10).
- [ ] Taxonomy validity check on the new task(s): kind distribution, per-kind
  ablation value, and whether the social kind is needed (Axis 2 design note).
- [ ] Exp 3 (if in scope): increase heterogeneity within/across environments → shared-policy methods degrade, semantic interface stays usable.

### Phase 8 (optional): Scaling
- [ ] Exp 7: agent count 3 → 5 → 10 → 20 where feasible; centralized shared KG vs pairwise communication.

## Naming / Conventions

- **Project codename**: ASH — matches repo path `QMUL/ASH` (the old "Action Space Heterogeneity in Federated Agentic Learning" expansion is retired; framing is now semantic knowledge sharing).
- **Triple schema**: `(subject, predicate, object, confidence)`.
- **Role semantics**: per-role named observation fields + named action menus keyed by role (observer/drone/provisioner) in `ash/envs/hemac.py`.

## Testing

- Self-check `demo()`/`__main__` per non-trivial module (ponytail convention).
- `pytest` suites were removed by decision; reintroduce only if a suite is explicitly requested.

## Open Decisions (to confirm)

- [x] Environment A: HeMAC (decided).
- [x] Extraction: LLM-based with rule-based fallback (decided).
- [x] Baseline scope: core four (B0/B2/B4/B5); B1/B3 deferred; MARL as reference points.
- [ ] Ablation arms settled: keep the no-confidence kg arm as the confidence-control, or drop it? (design doc first, code after)
- [ ] Kind taxonomy: 4 kinds (environmental / strategic / historical / social) adopted provisionally; social kept only if cross-task ablations confirm it.
- [ ] Query formulation: LLM-generated query vs. observation-derived tokens vs. embeddings.
- [ ] Vector store: numpy cosine similarity vs. FAISS/Chroma (only when measurably needed).
- [ ] Semantic dedup: clustering vs. LLM-based merging.
- [ ] Confidence mechanisms: which of source reliability / stale-fact detection / temporal decay first?
- [ ] KG completion in scope? (deferred)
- [ ] Privacy formalism beyond "no raw data leaves the client"? **Active research thread** — see `docs/RESEARCH_PLAN.md` §6 (mechanism and threat model TBD; measured from Step 0 by the leak audit).
- [ ] Environment B: exact task/eval design for the tool-use setting.
