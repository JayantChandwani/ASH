"""Environment C — heterogeneous AgentsNet extension.

Upstream: Thales-style role partitioning over the AgentsNet benchmark
(Grötschla et al., arXiv 2507.08616; vendored at ``~/opt/AgentsNet``).
The published benchmark is homogeneous (every node = same model, same
interface, full local view); our extension partitions nodes into ROLES
with disjoint observation slices and disjoint message schemas, so that
cross-role knowledge sharing is necessary for any solution.

Design references: docs/kg_v3_design.md (alignment mechanism),
docs/RESEARCH_PLAN.md §2b (environment portfolio), §5 (Step-0
instrumentation).

Status: SKELETON. The protocol is not registered yet (RESEARCH_PLAN
H0-v2 runs are gated on M0-het).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# Upstream vendored harness (reference + scoring semantics; not imported
# from ASH yet — running it needs langchain/langgraph, which we only
# adopt if we reuse their round loop instead of a minimal one).
UPSTREAM_REPO = "~/opt/AgentsNet"
UPSTREAM_TASKS = ("matching", "consensus", "coloring",
                  "leader_election", "vertex_cover")


class Role(str, Enum):
    """Node roles: each has its own observation slice AND message schema."""

    SENSOR = "sensor"        # observes (neighbor colors, edges); facts only
    ACTUATOR = "actuator"    # commits decisions (colors, matches); no sensing
    RELAY = "relay"          # forwards facts between components only
    VOTER = "voter"          # emits votes only (leader election / consensus)
    TELLER = "teller"        # tallies votes; never votes


# Per-role message schemas: the disjoint action spaces. Each role may only
# emit the listed JSON keys — enforced by the typed-output layer (same
# machinery as the HeMAC dynamic menus).
ROLE_SCHEMAS = {
    Role.SENSOR:    {"report", "request"},
    Role.ACTUATOR:  {"set_color", "match", "unmatch", "commit"},
    Role.RELAY:     {"forward"},
    Role.VOTER:     {"vote"},
    Role.TELLER:    {"tally"},
}


def partition_roles(node_ids: list[str], ratio: float = 0.5,
                    scheme: str = "alternating") -> dict[str, Role]:
    """Assign roles to nodes (the tunable-heterogeneity knob).

    scheme: "alternating" (guarantees actuator-sensor adjacency on regular
    graphs), "random" (seeded), or an explicit mapping. Returns
    {node_id: Role}.
    """
    raise NotImplementedError("M0-het: role partitioning lands here")


def observation_slice(role: Role, node_id: str, graph_state: dict) -> dict:
    """The role's local observation view (heavily restricted per role).

    SENSOR: neighbor states + edges. ACTUATOR: nothing beyond own
    commitments. RELAY: forwarded payloads only.
    """
    raise NotImplementedError("M0-het")


def message_schema(role: Role) -> dict:
    """Typed message schema (JSON) for the role — the action space."""
    raise NotImplementedError("M0-het")


def oracle(task: str, graph, solution) -> dict:
    """Exact ground-truth scoring (upstream task semantics): all-or-nothing
    network correctness + per-node correctness (RQ-3 relevance labels)."""
    raise NotImplementedError("M0-het")
