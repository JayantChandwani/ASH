# Vertex cover environment: Scout and Committer

Status: design agreed, not implemented. This document replaces the per-node
sensor/committer split for vertex cover only. Coloring, matching, consensus
and leader election keep the code in `ash/agentsnet/env.py` for now.

## 1. What is being tested

Can two agents with different abilities solve a task together when the only
way they can share anything is the federated knowledge graph (KG)?

- The task is vertex cover on one fixed AgentsNet graph. Scoring is
  upstream's `get_score` (coverage, then minimality), unchanged.
- One run is one graph. The KG starts empty and nothing carries over to the
  next graph. Knowledge about the graph's own nodes is therefore fine.
- Two agents per run, one per role. Each agent is one FL client.

## 2. Requirements

1. Neither agent can solve the task alone. Exchanging information through the
   KG is required.
2. The agents' action spaces are as different as possible, with no overlap.
3. Both agents put information into the KG and both use it. It is not one
   agent observing and the other acting.
4. The agents can learn which actions help, so they can build strategic facts.

## 3. Roles

| | Scout | Committer |
|---|---|---|
| Action | `inspect(node)`: reveals that node's neighbours. Changes nothing in the world. | `set(node, "Yes" or "No")`: changes one node's answer. |
| Sees | the node names, and the neighbours of the node it just inspected | the node names, every answer so far, and the **score** after each of its actions |
| Never sees | answers, score | any edge or neighbour list |
| Writes to the KG | edges it found (`CONNECTED_TO`) | its answers (`HAS_STATE answer=...`) and what each action did to the score (`CAUSES`, `DOES_NOT_AFFECT`) |
| Needs from the other | which nodes are worth inspecting: the Committer's answers and score effects | the edges, to know what to set |

Only the Committer sees the score. If both saw it, the Scout could follow the
Committer's progress without the KG, and the score would act as a hidden
channel between them.

## 4. Budgets

Each agent may take a fixed number of actions in total: `rounds x
local_epochs`, one action per local epoch. The environment enforces it, and an
action over budget is rejected and counted, so a runner cannot bypass it.

The budget exists because of a measurement. An agent that sees no edges but
sees the score after each action can hill-climb: flip a node, keep the flip if
the score went up. On random graphs it needs a median of about n actions to
reach a perfect cover, counting only the runs that succeed. It succeeds on
about 50-60% of graphs at 6 nodes, about 40% at 8, and about 17-27% at 12;
the other runs get stuck. So with a generous budget the Committer needs no
Scout. The budget must stay small enough that it cannot.

There is a risk: the Committer needs at least as many actions as the cover has
nodes (roughly 0.5n to 0.7n), and the lone hill-climber needs about n. The
window between them may be narrow. Section 7, step 0 measures it before
anything else is built.

## 5. Terms

- **Local epoch:** every agent observes, acts once, and extracts triples.
  Within an epoch the Scout acts first, then the Committer.
- **Round:** `local_epochs` local epochs, then upload, aggregate, broadcast.
  The plan is to test both 1 local epoch per round and several.
- **Run:** a fixed number of rounds on one graph. After the last round the
  Committer's standing answers are the final answers (no separate vote, since
  one agent decides every node).

## 6. Scoring and measurement

- The headline metric is the final score after the last round, and above all
  the share of runs with a perfect cover. A blind Committer already scores
  about 0.78 (5 nodes) to 0.81 (6 nodes) with the best fixed answer, so the
  mean alone says little.
- The harness also records the score after every round (`env.score()` in the
  round function). That curve is for analysis only. The Scout never sees it.
- Arms: independent agents (no KG), KG shared, and later KG with confidence.

## 7. Implementation plan

Each step is small, runnable on its own, and checked before the next.

0. **Calibrate the budget.** An experiment script, no new library code. It
   measures: (a) a lone Committer with score feedback, at each candidate budget;
   (b) a Committer given the full edge list, to confirm the budget is enough to
   finish; (c) a Scout alone, which scores 0 because it cannot change the
   world. Choose the smallest budget where (b) is near 100% and (a) is low. If
   no such budget exists, stop and rethink the design.
1. **The environment.** Rewrite `VertexCoverEnv` in
   `ash/agentsnet/tasks/vertex_cover.py` as its own class, using only
   `EnvConfig` and `load_graph` from `env.py`; it does not use the
   sensor/committer machinery. It keeps `observe`, `action_schema`, `act`,
   `score`, plus a per-agent action budget. Its self-check asserts that the
   Scout never sees answers or score, the Committer never sees an edge, each
   agent rejects the other's action, and the budget is enforced.
2. **Readers.** An observation-to-triples function per role, as in
   `ash/agentsnet/reader.py`. Score effects become causal triples by rule:
   the score went up after `set X Yes` gives (`set X Yes`, `CAUSES`, `score
   increase`), no change gives `DOES_NOT_AFFECT`, a drop gives `CAUSES` `score
   decrease`. The extractor needs a small hook that runs on each new unit
   together with the previous one. This does not use an LLM, because the
   LLM extraction we tried with `qwen2.5:7b` was not reliable.
3. **The round function.** One `round_fn` for `run_simulation`: each agent
   observes, acts, extracts, uploads, and the server aggregates and
   broadcasts. It uses `KGLog` and records the per-round score.
4. **The agents.** Prompts and retrieval for the two LLM agents, then the
   independent arm. Last, because it is the part most likely to change.

## 8. Known weak points

- The budget window in section 4 may not exist. Step 0 decides that.
- The Scout's need for the Committer is soft: with enough inspections it could
  look at every node without any guidance. Only a measured difference between
  guided and unguided Scouts would show the KG helps there.
- Score effects depend on the current answers, not only on the action. A
  fact like "set X Yes raised the score" was true then and may not stay true.
  The temporal-fact rules decide how long it lives.
- Whether an LLM can compute a cover from edge facts at all is a separate
  question from whether the agents coordinate.

## 9. Decisions behind this design

- Per-node agents (sensor/committer per node) were dropped: the task is about
  two agents coordinating, not one agent per node.
- Adder/Dropper (add versus drop) was dropped: the two actions mirror each
  other, so their action spaces are nearly the same.
- A pure observer/committer pair was dropped: it made the flow one-way.
- Showing the score to both agents was dropped: it creates a hidden channel.
