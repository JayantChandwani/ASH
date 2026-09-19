# HeMAC Experiment Findings → Pivot to Collab-Overcooked

**Date:** 2026-09-16
**Status:** Environment A (HeMAC) paused. Decision: move to Collab-Overcooked (Env A2).
**Context:** v2 pure-FedE stack (`docs/FEDE_PLAN.md`) with the HeMAC adapter.

---

## 1. What was run

FedE v2 architecture (all env-agnostic except the adapter):

- `ash/knowledge.py` — per-role `KnowledgeGraph`: triples, adjacency, synonymy edges,
  TransE model, HippoRAG-style retrieval (`query`/`recall`), fact inference (`_infer_facts`).
- `ash/fl/` — `FedServer` (concept registry + entity-table aggregation), `FedClient`
  (pull / local train / contribute entity rows), `run_round`.
- `ash/extractor.py` — rule-based obs → triples per role.
- `ash/agent.py` — LLM policy (qwen2.5:7b via ollama), role menus, recalled-knowledge injection.
- `ash/runner.py` + `ash/main.py` — seeds × rounds protocol, two arms:
  `fede` (server on) vs `independent` (local-only geometry).

Frozen protocol: **5 seeds × 10 rounds × 60 cycles**, 2 drones + 1 observer + 1 provisioner,
2 fixed targets, rescuing off. Paired worlds across arms (same seed → same episode).

Preceding Tier-1 synthetic gate (`scripts/test_fede_gate.py`): FedE > isolation on
cross-client link prediction, pooled **+0.031 → PASS**. The mechanism works on synthetic data.

## 2. Protocol results

| arm | mean orders/ep | per-seed means | wall |
|---|---|---|---|
| fede | **2.00** | [1.8, 2.3, 1.4, 2.7, 1.8] | 1813 s |
| independent | **1.84** | [1.6, 2.6, 2.6, 0.5, 1.9] | 3625 s |

Paired deltas (fede − independent): `+0.2, −0.3, −1.2, +2.2, −0.1`.
Within-run orders range 0–11 per episode. **No detectable effect; variance dominates.**
0 LLM fallbacks in both arms; losses collapse to ≈0.02 by round 9 in both arms.

## 3. Internal inspection (why the null result is expected)

Scripted-policy run, 3 rounds, dumping actual KG contents:

```
observer     5 entities,  6 unique triples
drone        6 entities, 11 unique triples (486 stored by round 2 — duplication)
provisioner  7 entities,  5 unique triples
shared entity names: {'target', 'zone_0_0', 'zone_0_1', 'zone_1_0'}
injected facts per decision: own-heavy; inferred ≈ 0–1; cross-client = 0.00 (all roles)
```

Additional measurements:

- **Env already communicates the target.** HeMAC relays the target position to BOTH drones
  and the provisioner (`world.observer_communication`; set by observer.py:102, read by
  drone.py:340 and provisioner.py:249). Nonzero communicated goal on **121/150** drone steps.
  Observer→drone knowledge transfer is therefore redundant with the environment.
- **Name mismatch across roles.** Observer names targets `target_1` (from POI list);
  drone/provisioner extract generic `target`. The synonymy layer does **not** bridge them:
  nomic cosine below the 0.85 threshold. Only `drone`/`drone_0`/`drone_1` link (0.86–0.88).
- **Cross-agent inference is structurally inert.** `_infer_facts` requires the receiving
  client to own the *relation* of the completed fact. Relations are private per role
  (FedE-faithful), and role relation vocabularies are disjoint
  (drone: charge/at/near/far/sees_obstacle; provisioner: can_go/located_in/near).
  The provisioner literally cannot express `(drone_0, charge, low)`.
- **KG content is repetitive and stale.** Raw accumulation, no dedup at storage:
  e.g. 75 copies of `(drone_0, charge, full)`; contradictory `target located_in zone_*`
  facts from different respawn locations coexist. Training over ~4000 near-duplicate
  triples on ~20 entities → memorization, not learning (loss → 0).
- Geometry is nearly identical across clients (shared-row cosine 0.95–0.97 post-train),
  so "whose geometry" barely matters at decision time.

## 4. Rescue analysis (rejected as a fix)

Enabling `rescuing_targets=True` would add pickup/carry/deliver, longer missions, and
provisioner drop-off/recharge points. But the new state is **not observable** by any agent:

| New state | Observable by | Extractable |
|---|---|---|
| `carried_targets` | nobody (not even the drone's own obs) | no |
| delivery events (+25) | nobody (reward only; `Agent.decide` never sees reward) | no |
| provisioner position | nobody (drones see other drones only) | no |
| "target claimed/delivered" | nobody | no |

The one genuinely sharable asymmetry — drone **battery** (private, observed) →
provisioner repositioning (it observes drone offset and can drive toward it) — already
exists without rescue, and the extractor already emits it. The failure is **transfer**
(pure FedE shares entity rows only), not triple generation. Rescue adds task depth but
cannot be reached by extraction tweaks.

## 5. Why HeMAC cannot test the hypothesis as wired

1. Environment provides the critical information natively (target broadcast), so orders
   do not depend on the knowledge channel.
2. Role action interfaces are bound to observation offsets (`fly_toward_goal/fly_to_base`);
   agents cannot act on most shared facts (no "go to provisioner", no navigate-by-zone).
3. Pure FedE cannot transfer role-specific facts (private relations, disjoint vocabularies);
   measured cross-client injection = 0.
4. Extractable knowledge is tiny, repetitive, and vocabulary-mismatched (`target` vs `target_1`).
5. Task success is dominated by LLM navigation noise; the effect size (if any) is far below
   episode variance at feasible seed counts.

## 6. Bugs found and fixed during this cycle (for the record)

- `orders` metric read `global_reward` at episode end, but HeMAC resets it every cycle
  (HeMAC.py:435) → count deltas during the episode (`ash/runner.py`).
- Default v2 config had no `poi_positions` → `number_of_POIs = 0` → zero targets existed.
- `_rel_ids` sorted predicates alphabetically → a new predicate shifted existing indices,
  aliasing trained rows and crashing `_infer_facts` (`index out of bounds`). Fixed to
  first-seen stable assignment + regression assert in `knowledge.py` demo.
- `_overlap` used intersection across all three roles (always 0); now ≥2-client share / union.
- Registry logging mismatch between arms (union-dedup vs per-client sum) — noted, not yet fixed.

## 7. Decision: move to Collab-Overcooked (Env A2)

Reasons:

- **Collaboration is enforced by construction**: resource-isolated sub-kitchens and
  asymmetric utensils (`utensil_agent0 = {pot, oven}`, `utensil_agent1 = {chopping_board,
  blender}`); items must cross via shared counters.
- **Asymmetric task knowledge and dependency chains**: tasks (30 recipes, 6 levels) require
  sequences (e.g. chop → boil → deliver) that no single agent can complete alone.
- **No built-in channel does the work for the agents** (unlike HeMAC's target broadcast),
  and prompt-level natural-language communication is part of the benchmark — the KG channel
  can be compared against it.
- Process-oriented metrics (initiate/respond collaboration, redundancy vs RATs) complement
  task completion.

What carries over: the env-agnostic stack (`knowledge.py`, `ash/fl/`, FedE training and
aggregation, `recall`/injection). What must be built: an env adapter over
`lib/overcooked_ai` (in use: a modified Overcooked-AI, Python 3.8), a rule extractor
(state → triples), role action menus, and a runner loop. Their OpenAI/vLLM harness is not used.

**Open architecture decision (blocking):** pure FedE (share entity rows only) cannot
transfer role-specific facts across asymmetric vocabularies — the same blocker found here.
Options:

- **A. Share triples** (dedup + confidence merge, server-side) — matches CLAUDE.md's
  central hypothesis ("shared, confidence-aware semantic world model"); partially reverses
  the FedE pivot.
- **B. FedE + shared relation registry** — latent-only, enables cross-predicate inference.
- **C. Canonical predicate vocabulary across roles** — cheap, risks semantic drift.
- **B'. FedE + fixed strategic lexicon** (built 2026-09-17, flag-gated default-off):
  share exactly three role-agnostic verb rows (`recommends`, `avoids`, `requires_first`,
  `ash/strategy.py LEXICON`), aggregated mean-over-owners like entity rows. Not a
  registry: fixed protocol constants, no alignment burden, leak bounded to
  strategy-phrase facts (the intended public artifact). Environmental verbs and all
  triples stay private. Synthetic evidence: `scripts/test_lexicon_gate.py` —
  cross-private MRR 0.000 → 0.127 (the H2 wall is structural, not weak); the
  HeMAC protocol run decides whether it pays off on orders/ep.

This must be settled before the Collab-Overcooked adapter is designed, because it determines
what crosses the wire.

## 8. Published HeMAC baselines (arXiv 2509.19512, Dansereau et al. / Thales, 2025)

Numbers read off Figure 4 (average shared reward per episode; +10 per reached
target, +25 per retrieved target in Complex Fleet, -20 obstacle collisions):
1M training steps, 10 runs each, BenchMARL, padded obs/action spaces, easiest
scenario of each challenge.

| Scenario | heuristic | IPPO | MAPPO | QMIX |
|---|---|---|---|---|
| Simple Fleet 1q1o | ~165 | ~330 | ~320 | ~0 (fails) |
| Fleet 3q1o | ~130 | ~140 | ~140 | ~0 |
| Complex Fleet 3q1o2p | ~190 | ~215 | ~150 | ~0 |

Paper's conclusions: SOTA MARL beats the simple rule-based heuristic only in the
simplest scenario; in Fleet and Complex Fleet neither IPPO nor MAPPO
significantly exceeds it (Complex Fleet: MAPPO < IPPO and < heuristic); QMIX
fails everywhere. High heterogeneity remains unsolved for SOTA MARL.

Comparability caveats vs our runs (do NOT cite as direct comparison):
- Different scenario: theirs 3q1o / 3q1o2p (easiest of each challenge, default
  episode length); ours 2 drones + 1 observer + 1 provisioner, max_cycles 60.
- Different metric: reward/episode (theirs) vs orders/episode = reward_delta/10
  (ours); their Complex Fleet reward includes +25 retrieval, our rescue is off.
- Different regime: 1M-step CTDE RL training vs our zero-shot LLM agents over
  10 federated rounds. Our arms (independent / FedE / +strategy+lexicon) are
  the controlled comparison; paper numbers are context only.

## 9. Artifacts

- Protocol results: `outputs/protocol_fede_5s_10r_1789565488.json`,
  `outputs/protocol_independent_5s_10r_1789567302.json`, log `outputs/comprehensive_20260916.log`.
- Tier-1 gate: `scripts/test_fede_gate.py` (PASS, +0.031 pooled cross-client MRR).
- Lexicon gate (2026-09-17): `scripts/test_lexicon_gate.py` — PASS: cross-private MRR
  0.000 → 0.127, cross-shared 0.138 → 0.148, own 0.222 → 0.185. Results also in
  RESEARCH_PLAN §7.
- Strategy layer: `ash/strategy.py` (rule-based transition rules → strategic triples;
  `python -m ash.strategy` self-check). Protocol flags: `--strategy`, `--share_lexicon`,
  `--temperature` (default 0.6 as before; 0.2 used from 2026-09-17 on — temp-0.6
  protocol results invalidated per RESEARCH_PLAN §9-2, both arms re-run at T=0.2).
  Default off = frozen protocol bit-identical; `embed_fn=None` now legal for offline.
- Inspection: `/tmp/opencode/inspect_kg.py` (throwaway; re-create if needed).
- Reproduction: `python -m ash.main --arm {fede,independent} --seeds 5 --rounds 10 --cycles 60`
  and `python -m ash.main --arm fede --strategy True --share_lexicon True --seeds 5 --rounds 10 --cycles 60`.
