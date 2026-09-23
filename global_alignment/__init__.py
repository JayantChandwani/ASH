"""kg-v3: federated construction of a consensus-aligned knowledge graph.

Shared mechanism (docs/kg_v3_design.md):
  - fixed relation classes (protocol constants)
  - anonymous global concept table + relation scorer, trained on
    belief-fused evidence from all clients
  - per-client alignment encoder mapping local entities onto global
    concepts (no names ever leave the client)
"""
