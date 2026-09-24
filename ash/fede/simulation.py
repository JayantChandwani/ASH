"""Simulation of the FedE round loop.

Round (docs/FEDE_PLAN.md §2): register -> broadcast -> local train -> aggregate.
Run ``python -m fede.simulation`` for the self-check.
"""
from __future__ import annotations

from ash.fede.client import FedClient
from ash.fede.server import FedServer
from ash.knowledge import KnowledgeGraph


def run_round(server: FedServer, clients: list[FedClient],
              local_epochs: int = 5, share_lexicon: bool = False) -> dict[str, list[float]]:
    """One FedE round: register -> broadcast -> local train -> aggregate.

    ``share_lexicon`` additionally aggregates and broadcasts the strategic
    verb rows (hemac/strategy.py LEXICON). Off = plain FedE, bit-identical.
    """
    for c in clients:
        server.register(c.concepts)
    E_g, registry = server.broadcast()
    R_lex = server.broadcast_lexicon() if share_lexicon else {}
    losses: dict[str, list[float]] = {}
    for c in clients:
        c.pull(E_g, registry, R_lex)
        losses[c.name] = c.train(local_epochs)
    server.aggregate([c.contribute() for c in clients],
                     [c.contribute_lexicon() for c in clients] if share_lexicon else None)
    return losses


def demo():
    """Hand-computed aggregation + registration + decreasing local loss."""
    import torch

    torch.manual_seed(0)
    server = FedServer()
    A = FedClient("A", KnowledgeGraph([("a", "R", "b"), ("b", "R", "c")]))
    B = FedClient("B", KnowledgeGraph([("b", "S", "c"), ("c", "S", "d")]))

    # 1. new concepts register
    server.register(A.concepts + B.concepts)
    assert set(server.registry) == {"a", "b", "c", "d"}
    assert server.E_g.size(0) == 4

    # 2. aggregation formula exact on a hand-computed case
    x, y = torch.randn(32), torch.randn(32)
    server.aggregate([{"b": x}, {"b": y}])
    assert torch.allclose(server.E_g[server.registry["b"]], (x + y) / 2), "mean over owners"

    # 3. round loop runs, local loss decreases
    last = {}
    for _ in range(3):
        last = run_round(server, [A, B], local_epochs=5)
    assert last["A"][-1] < last["A"][0], f"loss should decrease: {last['A']}"

    # 4. lexicon aggregation: mean over contributing clients (same formula)
    x, y = torch.randn(32), torch.randn(32)
    server.aggregate([{"a": x}, {}], [{"recommends": x}, {"recommends": y}])
    assert torch.allclose(server.R_lex["recommends"], (x + y) / 2), "lexicon mean"

    # 5. lexicon adoption: row lands in the model, readout-eligible, no shift
    kg3 = KnowledgeGraph([("h1", "recommends", "t1")])
    torch.manual_seed(1)
    reg3 = {n: i for i, n in enumerate(["h1", "t1", "x1", "x2"])}
    row = torch.randn(32)
    kg3.pull(torch.empty(4, 32).uniform_(-0.3, 0.3), reg3, {"requires_first": row})
    assert kg3.model is not None, "pull() must create the model"
    assert kg3._rel_ids()["requires_first"] == 1, kg3._rel_ids()   # appended, stable
    assert torch.allclose(kg3.model.rel[1], row), "adopted row must be exact"
    assert "requires_first" in kg3._trained_rels
    assert kg3.lexicon_rows(("recommends", "avoids")).keys() == {"recommends"}

    print(f"fl demo ok: registry={server.registry}; "
          f"A loss {last['A'][0]:.3f}->{last['A'][-1]:.3f}, "
          f"B loss {last['B'][0]:.3f}->{last['B'][-1]:.3f}")


if __name__ == "__main__":
    demo()
