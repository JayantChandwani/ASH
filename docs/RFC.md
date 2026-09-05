# RFC: Action Space Heterogeneity in Federated Agentic Learning

## Motivation

Hospitals run specialized departments (Radiology, ICU, Pharmacy, Lab, Cardiology) that each perform different tasks on different data. Radiologists annotate scans, pharmacists dispense drugs, and ICU doctors adjust ventilators. These departments have completely different action spaces and data types. Current federated learning assumes everyone shares the same model and task, which does not apply here.

Yet knowledge flows between departments in practice. A lab finding can change a cardiologist's treatment plan. A pharmacist catching a drug interaction can save an ICU patient. The challenge is that patient data cannot leave the hospital, but the relational knowledge derived from it potentially can. We ask whether a shared knowledge graph can transfer this kind of structured knowledge across departments with different action spaces and data, while respecting privacy.

## Existing Work

### Parametric Approaches

Parametric methods share model parameters, gradients, or weights between clients. They require aligned model architectures or action spaces.

**FedAvg / FedProx** are foundational federated learning algorithms that aggregate local model updates via weighted averaging. They assume all clients train the same model on the same task with the same action space. FedProx adds a proximal term to handle slight data heterogeneity but still requires architectural alignment. These fail when clients perform fundamentally different tasks.

**FedGUI** (2026) benchmarked federated GUI agents across mobile, web, and desktop platforms. It manually defined a unified 17-action space spanning all platforms (click, type, scroll, long-press, hotkey, etc.). This harmonization enabled a single model to be trained across platforms. The approach works when action spaces can be unified at design time, but does not scale to semantically disjoint domains where actions are inherently different (e.g., annotating a scan vs. dispensing a drug).

**FedSSA** (ICML 2026) addressed graph federated learning with both node feature heterogeneity and structural topology heterogeneity. It proposed semantic alignment (class-wise node distributions) and structural alignment (spectral energy measures) to share knowledge across clients. While it handles dual heterogeneity, it assumes graph-structured input data and does not address heterogeneous action spaces across agents.

**Collins et al.** (ICML 2021) proposed learning a shared data representation with unique local heads for personalized federated learning. The shared representation captures common features while local heads handle task-specific differences. This works when clients share the same task but have different label distributions. It does not apply when the tasks themselves are different with incompatible action spaces.

### Non-Parametric Approaches

Non-parametric methods share knowledge, prototypes, embeddings, or structured representations rather than model parameters. They can handle more heterogeneous settings.

**FedGraphCollab** (2025) proposed a federated knowledge graph framework for secure multi-agent collaboration without sharing raw data. Agents jointly learn and reason over a shared knowledge graph. This is closest to the proposed work, but it assumes agents can align on a common graph schema and does not specifically address action space heterogeneity where agents have fundamentally different operations.

**FedAgentKE** (2025) enabled federated semantic knowledge evolution across heterogeneous agents by sharing reasoning abstractions (semantic knowledge units) rather than parameters. It distills local execution experiences into transferable units and synchronizes them through a federated knowledge pool. It handles cross-framework and cross-task settings but operates at the unstructured semantic level, not using structured relational graphs.

**AproMFL** (2025) used adaptive prototypes for knowledge transfer across clients with mixed modalities and heterogeneous tasks without requiring unified labels. Clients construct prototypes that represent their local data, and the server aggregates them into global prototypes. It handles modality and task heterogeneity but shares prototype representations, not structured relational knowledge that captures task-action-state-outcome relationships.

### Gap

None of these works specifically address the case where agents have fundamentally different, non-unifiable action spaces and must share structured knowledge (e.g., a knowledge graph) that transfers across domains. Parametric methods require aligned architectures. Non-parametric methods share unstructured representations. The missing piece is a framework that shares structured relational knowledge across agents whose action spaces are semantically disjoint.

## Constraints

- **No raw data leaves the client.** Patient data, interaction logs, and even execution trajectories must remain local. Sharing trajectories counts as data leakage because they contain sensitive information about decisions made on private data.
- **Each client runs a different task.** Radiology performs image annotation, Pharmacy handles drug dispensing, ICU manages ventilator adjustment. These are fundamentally different objectives, not variations of the same task.
- **Action spaces are incompatible.** The set of executable operations differs across clients. There is no natural overlap between `annotate_scan`, `dispense_drug`, and `adjust_ventilator`. Manual unification is impractical for semantically disjoint domains.
- **Data modalities might differ.** Clients operate on different data types (medical images, time-series vitals, transactional records, text reports). A single model architecture cannot natively handle all modalities.
- **Clients might have heterogeneous compute.** Some clients might run on hospital servers with GPU access, others on edge devices with limited resources. The framework must not assume uniform computational capability.

## Proposed Solution
### Problem Setup

We evaluate on a multi-robot warehouse scenario with three robot types:

| Robot | Actions | Observes |
|-------|---------|----------|
| **Picker** | `grasp`, `release`, `scan_barcode` | Item weight, fragility, barcode |
| **Transporter** | `move_to`, `stop`, `set_speed`, `route` | Warehouse layout, distance, obstacles, battery |
| **Charger** | `charge`, `idle`, `check_battery` | Battery levels, charge rates, time-to-dead |

The shared goal is to maximize orders fulfilled per hour. Knowledge transfers between robots: item properties affect routing decisions, routing decisions affect battery drain, battery state affects which orders can be taken.

### Local KG Construction

Each robot builds a local knowledge graph from its own experience. The schema is anchored to the shared end goal (orders per hour), not each robot's local objective. Top-level concepts include items, zones, time, and outcomes — anything that affects the shared goal.

Each robot contributes triples using its own local vocabulary. A triple has the form `(entity, relation, entity, confidence_score)`. For example, the Picker might produce:

```
(heavy_fragile_item, requires_care, slow_grasp, 0.85)
(fast_grasp, causes, slippage_on_heavy_fragile, 0.72)
```

While the Transporter produces:

```
(heavy_fragile_item, requires_care, slow_route, 0.88)
(long_distance, increases, battery_drain, 0.91)
```

Triples are extracted from local model decisions or directly from observed patterns. No raw observations, action sequences, or trajectories are shared.

### What Gets Shared

Only distilled triples leave the client: `(concept_A, relationship, concept_B, confidence)`. Triples are abstract enough to not reveal client-specific data. They describe relational patterns (e.g., "heavy fragile items need careful handling") rather than specific instances (e.g., "item #4521 was dropped at 10:32am").

Optionally, triple embeddings can be shared alongside raw triples for denser representation and better semantic matching during aggregation.

### Server Aggregation

The server collects triples from all clients and performs three operations:

**Deduplication.** Periodically, the server runs semantic clustering or LLM-based deduplication to merge equivalent concepts. For example, "heavy_fragile" from the Picker and "fragile_heavy" from the Transporter are merged into a single concept. This promotes a shared vocabulary across clients without requiring upfront agreement on terminology.

**Conflict resolution.** When the same triple appears with different confidence scores from different clients, the server resolves conflicts using weighted averaging (weighted by client reliability or data volume).

**KG completion.** The server fills missing links in the shared KG using federated KG completion methods. If the Picker knows "heavy fragile items need slow grasps" and the Transporter knows "heavy fragile items need slow routes," the server can infer that heavy fragile items generally require careful handling, even for robot types that have not explicitly observed this.

The output is a shared global KG with unified concepts that all clients can query.

### Client Usage

Each client uses a two-stage retrieval process to query the shared KG:

**Stage 1: Structural pre-filter.** Each client defines which entity types are relevant to its domain. The Charger, for example, only considers triples involving Battery, Robot, Location, and Time. It ignores triples about item fragility or zone congestion. This is a fast, deterministic filter that narrows the search space before any semantic matching occurs.

**Stage 2: RAG pull.** From the filtered subset, the client encodes its current state as a query and retrieves the top-k most relevant triples via embedding similarity. For example, when the Picker is about to grasp a heavy fragile item, it queries with "grasping heavy fragile item" and retrieves triples about careful handling.

The retrieved triples are injected into the client's system prompt as context. The client still makes its own decisions, but informed by cross-domain knowledge.

### End-to-End Flow

```
Round t:
  1. Each client runs episodes locally
  2. Each client extracts triples from experience
  3. Clients send triples to server (not raw data)
  4. Server merges, deduplicates, stores in shared KG

Round t+1:
  5. Each client queries shared KG with current state
  6. Retrieved triples injected into system prompt
  7. Client makes decisions informed by cross-domain knowledge
  8. Repeat from step 1
```

### Evaluation Plan

**Baselines.**
- Independent: robots train with no sharing
- Shared embedding: robots share averaged KG embeddings (no structured triples)
- Full shared KG: the proposed approach

**Metrics.**
- Orders per hour (primary)
- Transfer accuracy: does cross-domain knowledge improve individual task performance
- Communication cost: bytes transferred per round
- Privacy leakage: can raw data be reconstructed from shared triples

**Ablation studies.**
- Triple format: raw triples vs. triple embeddings vs. subgraph summaries
- Aggregation method: simple averaging vs. semantic clustering vs. LLM deduplication
- Retrieval strategy: structural filter only vs. RAG only vs. both
- Top-k retrieval: vary k to find the accuracy-context tradeoff

## Research Questions

1. Does sharing knowledge actually lead to better execution of local tasks?
2. Does semantic retrieval actually help for longer tasks or does it cause deterioration?
3. How much does the shared representation drift over time and how does that affect the overall task?
