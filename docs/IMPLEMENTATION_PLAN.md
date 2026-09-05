# Implementation Plan — Action Space Heterogeneity in Federated Agentic Learning

## TL;DR

Build a federated learning system where heterogeneous agents (different action spaces, different data) extract knowledge triples from their local experience, share them to a central server which merges them into a shared Knowledge Graph (KG), and each client then queries this shared KG to inform its own decisions. Evaluate whether cross-domain knowledge sharing improves per-client and overall performance.

## Research Questions (from RFC)

1. Does sharing knowledge actually lead to better execution of local tasks?
2. Does semantic retrieval actually help for longer tasks or does it cause deterioration?
3. How much does the shared representation drift over time and how does that affect the overall task?

## Proposed Architecture

```
                    ┌─────────────────────────────┐
                    │        SERVER               │
                    │  - collects triples         │
                    │  - dedup (clustering/LLM)   │
                    │  - conflict resolution      │
                    │  - KG completion            │
                    │  - SHARED GLOBAL KG         │
                    └─────────────▲───────────────┘
                                  │ triples up / KG down (rounds)
         ┌────────────┬────────────┴───────────┬────────────┐
         ▼            ▼                        ▼            ▼
      Client A     Client B                Client C      ...
     (Picker)    (Transporter)             (Charger)
  - local env    - local env               - local env
  - extract KG   - extract KG              - extract KG
  - query shared - query shared            - query shared
     KG             KG                        KG
```

### Component 1: Environment / Dataset (Client)

Three robot roles with different action spaces and observations sharing one goal (maximize orders/hour):

| Robot | Actions | Observes |
|-------|---------|----------|
| Picker | grasp, release, scan_barcode | item weight, fragility, barcode |
| Transporter | move_to, stop, set_speed, route | layout, distance, obstacles, battery |
| Charger | charge, idle, check_battery | battery levels, charge rate, time-to-dead |

**Option A (fast start): HeMAC** — existing benchmark with heterogeneous action spaces, established baselines.
**Option B (matches RFC): Custom RWARE-style / TA-RWARE** — modifies warehouse RWARE to add role heterogeneity.

Start with whichever is available; the framework should be env-agnostic.

### Component 2: Local KG Extraction (Client)

After each episode, each client extracts knowledge triples `(subject, predicate, object, confidence)` from its experience.

- From **RL transitions**: parse `(state, action, next_state, reward)`, distill noteworthy patterns.
- From **LLM agents**: prompt the model to output triples given a transcript.
- Filter to triples anchored on the shared goal schema (items, zones, time, outcomes).

### Component 3: Server Aggregation

- **Collect** triples from all clients.
- **Deduplicate**: semantic clustering or LLM-based merging of equivalent concepts (e.g. `heavy_fragile` ↔ `fragile_heavy`).
- **Resolve conflicts**: weighted averaging of confidence across clients.
- **KG completion** (optional): infer missing links.
- Emit a **shared global KG**.

### Component 4: Client Query / Usage

Two-stage retrieval into the local policy:
1. **Structural pre-filter** — client keeps only triples about entity types relevant to its domain.
2. **RAG pull** — encode current state, retrieve top-k most similar triples (embedding similarity).
3. Inject retrieved triples into the agent's context (system prompt for LLM agents, or as extra observations for RL policies).

## Implementation Phases

### Phase 0: Environment & Baselines (Foundation)

**Goal**: A working simulator with per-client training and a no-sharing baseline.

- [ ] Set up environment (HeMAC or RWARE-based).
- [ ] Implement independent per-role training (no sharing) → **baseline performance**.
- [ ] Verify task runs, reward signal is meaningful.
- [ ] Record orders/hour for each role independently.

### Phase 1: Triple Extraction (Local KG)

**Goal**: Take raw experience → structured triples.

- [ ] Simple rule-based triple extraction from transitions.
- [ ] (Later) LLM-based extraction from transcripts.
- [ ] Unit-test extraction correctness on crafted episodes.
- [ ] Store local KG per client.

### Phase 2: Server Aggregation (Shared KG)

**Goal**: Merge local KGs into one shared KG.

- [ ] Collect triples from all clients.
- [ ] Implement deduplication (start with exact-name matching, then semantic clustering / LLM).
- [ ] Implement conflict resolution (weighted averaging).
- [ ] Implement KG completion (start simple: transitive inference; later: embedding-based).
- [ ] Output shared global KG.

### Phase 3: Client Retrieval & Usage (RAG)

**Goal**: Clients query and use shared KG.

- [ ] Implement structural pre-filter per client role.
- [ ] Implement embedding + vector search (top-k retrieval).
- [ ] Inject retrieved triples into agent context/prompt.
- [ ] Wire retrieval into training/execution loop.

### Phase 4: Full Federated Loop

**Goal**: End-to-end rounds as described in RFC.

- [ ] Run multi-round federated training, alternating local train → share → aggregate → retrieve.
- [ ] Support partial participation (not all clients every round).
- [ ] Log per-round shared KG state, transfer, and per-client metrics.

### Phase 5: Evaluation & Ablations

**Goal**: Answer research questions.

- [ ] Compare: independent vs. shared-embedding vs. full-shared-KG.
- [ ] Ablations:
  - Triple format: raw triples vs. embeddings vs. subgraphs.
  - Aggregation: averaging vs. clustering vs. LLM dedup.
  - Retrieval: filter-only vs. RAG-only vs. both.
  - Top-k: vary k.
- [ ] Measure: orders/hour, transfer accuracy, communication cost, privacy leakage.
- [ ] Study drift of shared representation over rounds (RQ3).

## Naming / Conventions

- **Project codename**: ASH (Action Space Heterogeneity) — matches repo path `QMUL/ASH`.
- **Triple schema**: `(subject, predicate, object, confidence)`.
- **Role config**: per-client entity-type filter keyed by role name (picker/transporter/charger).

## Testing / Linting

- Use `pytest` for unit tests (extraction correctness, aggregation dedup, retrieval filtering).
- Keep tests small and focused; no heavy framework requirements.
- One self-check (`demo()`/`__main__`) per non-trivial module (per ponytail convention).

## Open Decisions (to confirm)

- [ ] HeMAC vs. custom RWARE/TA-RWARE environment.
- [ ] RL-transition-based extraction vs. LLM-based extraction (or both).
- [ ] Backing vector store: simple numpy cosine similarity vs. a library (FAISS/Chroma).
- [ ] Whether KG completion is in-scope for v1.
- [ ] Privacy formalism in-scope for v1 (likely deferred; just "no raw data leaves client").
