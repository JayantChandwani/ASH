# Heterogeneous LLM Agent Collaboration — Research Direction

## 1. Core Research Problem

The project should be framed **not primarily as federated RL**, but as a general problem of:

> **How can heterogeneous LLM agents with different roles, capabilities, observations, and action/tool interfaces collaborate through a shared semantic representation?**

The motivating scenario has multiple agents that must cooperate toward a common goal while having fundamentally different capabilities.

Current prototype:
- **Observer**
- **Quadcopter**
- **Provisioner**
- Python implementation using **HeMAC**
- Each agent has its own action space.
- Agents share information through a common knowledge graph (KG).
- Local LLMs extract relevant facts from observations and represent them as triples such as:
  `(subject, relation/object, confidence)`.
- These facts are currently injected into agents' system prompts.

The key idea is that the agents do **not** need to share policies, parameters, or action representations. Instead, they communicate through a common semantic/world representation.

---

## 2. Stronger Conceptual Framing

The most promising framing is:

> **Semantic Knowledge Sharing for Heterogeneous LLM Agent Collaboration**

or more specifically:

> **Action-space-agnostic semantic coordination for heterogeneous LLM agents.**

The central hypothesis is:

> **Heterogeneous LLM agents can coordinate effectively by communicating through a shared, confidence-aware semantic world model, even when their observation spaces, capabilities, and action interfaces are incompatible.**

The KG should be viewed as a **shared semantic workspace / world model**, rather than merely a communication format.

Conceptually:

```text
                 Shared Semantic World Model
                           │
          ┌────────────────┼────────────────┐
          │                │                │
      Observer          Quadcopter      Provisioner
          │                │                │
      perceive()          fly()          deliver()
          │                │                │
          └────────────────┼────────────────┘
                           │
                    Shared KG / Belief
                           │
                    Relevant retrieval
                           │
                    Agent-specific LLM
                           │
                       Action/tool
```

The important property is:

> **The communication interface is decoupled from the agents' capabilities.**

An Observer does not need to understand how to fly, and a Quadcopter does not need to understand how to provision supplies. They only need to understand shared semantic facts about the world.

---

## 3. Why the Idea Is Potentially Novel

The individual components are **not novel by themselves**:

- Federated MARL has been studied.
- Heterogeneous action spaces in MARL have been studied.
- LLM-based multi-agent systems have been studied.
- Semantic/graph communication in MARL has been studied.
- Knowledge graphs for LLM-agent coordination have been studied.
- Federated knowledge/LLM systems are emerging.

Therefore, the project should **not** claim novelty from simply combining "LLM + KG + federated learning + MARL."

The potentially novel contribution is the combination and framing:

> **A shared, action-space-independent semantic world model for collaboration among heterogeneous LLM agents.**

The particularly interesting distinction is between:

### Policy/parameter sharing
Agents try to exchange learned policies or parameters.

This is difficult when:
`ActionSpace_i != ActionSpace_j`.

### Raw communication
Agents exchange observations/messages.

This can be expensive, noisy, privacy-sensitive, and difficult to scale.

### Semantic knowledge sharing
Agents convert private/local observations into structured semantic facts and contribute them to a shared world model.

```text
Local observation
      ↓
LLM semantic extraction
      ↓
(subject, relation, object, confidence)
      ↓
Shared semantic world model
      ↓
Agent-specific retrieval
      ↓
Agent LLM
      ↓
Agent-specific action
```

This is **action-space agnostic**.

---

## 4. Important Terminology: "Federated"

Be careful with the term **federated learning**.

If agents merely share a common KG while operating in the same environment, a reviewer may ask:

> Why is this federated learning rather than distributed multi-agent coordination?

A stronger federated formulation would impose constraints such as:
- local observations/trajectories remain private;
- raw observations are not shared;
- only semantic knowledge updates are communicated;
- agents may locally adapt/train their own models;
- the shared artifact is knowledge rather than a common policy.

Possible terminology:
- **Federated semantic knowledge sharing**
- **Decentralized semantic collaboration**
- **Federated knowledge-mediated coordination**

Do not make "federated learning" the central claim unless the architecture genuinely satisfies an FL formulation.

---

## 5. Current Approach and Main Architectural Improvement

### Current prototype

```text
Agent observation
      ↓
LLM extraction
      ↓
Triple
      ↓
Shared KG
      ↓
Serialize KG
      ↓
Add to system prompt
```

This is a useful proof of concept but should probably **not be the final architecture**.

A reviewer could reasonably argue:

> "This is just shared textual memory with extra structure."

### Recommended architecture

Make the KG **operational** through retrieval:

```text
                 Local observation
                        │
                        ▼
                   Agent LLM
                        │
                  Generate query
                        │
                        ▼
                Shared semantic KG
                        │
                 Relevant subgraph
                        │
                        ▼
                   Agent LLM
                        │
                        ▼
                 Action / tool call
```

Only relevant knowledge should enter the agent's context.

This turns the KG into a true semantic coordination mechanism rather than a prompt dump.

---

## 6. Confidence / Belief Representation

The confidence field may become a major part of the research rather than merely metadata.

Represent knowledge as:

```text
(subject, relation, object, confidence)
```

For example:

```text
(observer_1, detected, target_1, 0.95)
(target_1, located_at, region_5, 0.91)
(provisioner_1, carrying, medical_kit, 0.99)
```

More importantly, different agents may provide conflicting information:

```text
Observer:
(target_1, located_at, region_A, 0.92)

Quadcopter:
(target_1, located_at, region_A, 0.61)

Provisioner:
(target_1, located_at, region_B, 0.78)
```

This creates a potentially stronger research problem:

> **Can heterogeneous agents construct and exploit a shared probabilistic semantic world model under noisy, incomplete, and conflicting observations?**

Potential mechanisms:
- confidence-weighted fact fusion;
- stale-fact detection;
- contradiction resolution;
- source reliability;
- temporal knowledge;
- belief updates.

This is potentially more interesting than focusing on LLM extraction alone.

---

## 7. Recommended Baselines

Do not compare against only one RL algorithm. Use a hierarchy that isolates the contribution of semantic knowledge sharing.

### B0 — Independent agents

Each agent only sees its own local observation.

```text
Observation → Agent LLM → Action
```

Measures the value of collaboration itself.

### B1 — Raw observation/message sharing

Agents directly communicate observations/messages.

Tests whether the KG is better than unrestricted communication.

### B2 — Shared textual memory

Agents write/read shared natural-language memories.

Tests whether a KG is better than ordinary shared textual memory.

### B3 — RAG/vector memory

Store information in a vector database and retrieve relevant text.

Tests whether explicit graph structure provides value beyond generic retrieval.

### B4 — KG without confidence

Use structured triples but remove confidence.

Tests the contribution of uncertainty representation.

### B5 — Proposed KG + confidence

Shared semantic KG with relevant subgraph retrieval and confidence-aware knowledge.

This is the main proposed method.

### Conventional MARL baselines

Where appropriate:
- IPPO
- MAPPO
- QMIX
- heterogeneous federated RL methods

These should be treated as **algorithmic reference points**, not necessarily direct competitors to LLM agents.

A particularly relevant line of work is federated MARL for heterogeneous action spaces, where policy sharing becomes problematic because agents have incompatible actions.

---

## 8. Recommended Experiments

### Experiment 1 — Does shared knowledge improve collaboration?

Compare:

```text
Independent
vs
Shared text
vs
RAG
vs
KG
vs
KG + confidence
```

Primary metrics:
- task completion
- reward/success
- number of failed actions
- planning quality

### Experiment 2 — Does semantic structure matter?

Compare:
- raw communication
- shared text
- vector/RAG memory
- KG

The goal is to show that the gain comes from the **semantic organization and retrieval**, not simply giving agents more information.

### Experiment 3 — Increasing heterogeneity

Gradually make agent interfaces more different.

Test whether methods relying on shared policies or action representations degrade while the semantic interface remains usable.

### Experiment 4 — Partial observability

Increase:
- missing observations
- sensor noise
- incomplete information

Hypothesis:

> Semantic knowledge sharing becomes increasingly valuable as local observations become insufficient.

### Experiment 5 — Conflicting information

Inject:
- noisy facts
- contradictory observations
- stale facts
- unreliable agents

Evaluate whether confidence-aware knowledge fusion improves robustness.

### Experiment 6 — Communication efficiency

Measure:
- bytes/messages exchanged
- LLM calls
- input/output tokens
- number of KG updates
- retrieval size

A useful hypothesis is that retrieving relevant semantic knowledge is more efficient than broadcasting everything.

### Experiment 7 — Scaling

Test increasing numbers of agents:
`3 → 5 → 10 → 20` where feasible.

Study whether centralized/shared semantic knowledge scales better than pairwise communication.

---

# 9. Do Not Restrict the Project to RL

HeMAC is useful because it provides a difficult heterogeneous environment, but RL should be treated as **one evaluation setting**.

The strongest way to demonstrate generality is to add a second, non-RL environment.

## Recommended second environment: cooperative planning / tool use

Create a simple textual or tool-based disaster-response task.

Example roles:

### Observer

```text
search_area()
identify_object()
report_observation()
```

### Quadcopter

```text
fly_to(location)
inspect(location)
track(target)
```

### Provisioner

```text
check_inventory()
deliver(item, location)
```

Each agent has completely different capabilities and tools.

They must jointly solve a task such as:

> Locate an injured person, determine what supplies are required, determine where those supplies are available, and coordinate delivery.

No RL is required.

The shared KG could contain:

```text
(person_7, located_at, region_B)
(person_7, requires, medical_kit)
(medical_kit, stored_at, warehouse_A)
(drone, capable_of, aerial_transport)
(provisioner, capable_of, ground_delivery)
```

The agents use the KG to coordinate their plans and tool calls.

---

## 10. Ideal Two-Environment Evaluation

Use the same semantic collaboration architecture in two fundamentally different settings.

### Environment A — Embodied sequential execution

**HeMAC / RL**

```text
Observer ──┐
Drone ─────┼──> Dynamic environment
Provisioner┘
```

Tests:
- sequential decision-making
- partial observability
- heterogeneous action spaces
- embodied execution

### Environment B — LLM planning/tool use

```text
Observer ──┐
Drone ─────┼──> Task/tool environment
Provisioner┘
```

Tests:
- planning
- tool use
- heterogeneous capabilities
- semantic collaboration

Only the downstream execution mechanism changes.

Therefore:

```text
                     Shared Semantic KG
                            │
             ┌──────────────┴──────────────┐
             │                             │
       RL / Embodied                  Planning /
         Execution                    Tool Use
             │                             │
       HeMAC environment              Task environment
```

This provides strong evidence that the method is **orthogonal to the underlying execution paradigm**.

---

# 11. What the Final Research Question Could Be

A strong formulation is:

> **How can heterogeneous LLM agents with incompatible observation and action interfaces collaborate through a shared semantic world model?**

More specific technical question:

> **Can confidence-aware semantic knowledge sharing provide an action-space-independent coordination interface for heterogeneous LLM agents?**

Potential paper framing:

> **Semantic Knowledge Sharing for Heterogeneous LLM Agent Collaboration**

with the central technical contribution:

> A shared, confidence-aware semantic world model that allows heterogeneous agents to exchange useful knowledge without requiring shared policies, shared action spaces, or unrestricted raw observation sharing.

---

# 12. Recommended Project Direction

Do **not** abandon HeMAC.

Instead:

1. Keep HeMAC as the first/primary embodied benchmark.
2. Reframe the project around **heterogeneous LLM collaboration**, not RL.
3. Replace "dump the KG into the system prompt" with **query-driven semantic retrieval**.
4. Make confidence/uncertainty a first-class component.
5. Compare against independent agents, raw communication, shared text, RAG, and KG variants.
6. Add one lightweight non-RL planning/tool-use environment.
7. Treat federated learning as a mechanism/constraint rather than the entire identity of the project.

The strongest overall narrative is:

```text
                 Heterogeneous LLM Agents
                          │
                          │
                Need to collaborate
                          │
             incompatible capabilities
                          │
                          ▼
              Shared Semantic Interface
                          │
                   Confidence-aware
                   semantic world model
                          │
             ┌────────────┴────────────┐
             │                         │
       Embodied / RL             Planning / Tools
             │                         │
           HeMAC                 Task environment
```

The key scientific claim is therefore **not**:

> "LLMs perform better in RL when given a knowledge graph."

It is:

> **"A shared semantic world model can serve as an action-space-independent coordination interface for heterogeneous LLM agents."**

That is the research direction with the clearest novelty and the broadest applicability.
