"""Knowledge machinery: triples, the client-side KnowledgeGraph, and TransE.

``KnowledgeGraph`` is the single owner of a client's knowledge state:
entities, triples, adjacency (fact + synonymy edges), the TransE model, local
training, and HippoRAG-style retrieval (PPR + readout). ``FedClient`` (fl/) is
a thin federated wrapper around it.

Privacy: everything in here is client-local. Only ``entity_rows`` leaves.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Triple:
    """A single relational fact with a confidence in [0, 1].

    ``source`` is the originating client/role, recorded for provenance.
    """

    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source: str = ""

    def key(self) -> tuple[str, str, str]:
        """The identity of the fact (s,p,o) — used for exact dedup."""
        return (self.subject, self.predicate, self.object)

    def __post_init__(self):
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "subject", self.subject.strip())
        object.__setattr__(self, "predicate", self.predicate.strip())
        object.__setattr__(self, "object", self.object.strip())


def merge(confidences: list[float]) -> float:
    """Confidence-weighted resolution of the same fact from multiple clients.

    Self-weighted average: confident sources dominate conflicting ones
    (e.g. [0.9, 0.1] -> 0.82, plain mean would give 0.5). Falls back to 0.0
    for an empty list.
    """
    if not confidences:
        return 0.0
    weights = sum(confidences)
    return sum(c * c for c in confidences) / weights if weights > 0 else 0.0


# ------------------------------------------------------------------ TransE

class TransE(torch.nn.Module):
    """TransE (L1) scorer over a (growable) entity table + relation table.

    FedE init (docs/FEDE_PLAN.md §3): range ``(gamma + epsilon) / hidden_dim``,
    uniform ``U(-range, range)``; score ``gamma - ||h + r - t||_1``.
    """

    def __init__(self, nentity: int, nrelation: int, hidden_dim: int = 32,
                 gamma: float = 8.0, epsilon: float = 2.0):
        super().__init__()
        self.gamma = gamma
        self.embedding_range = (gamma + epsilon) / hidden_dim
        self.ent = torch.nn.Parameter(
            torch.empty(nentity, hidden_dim).uniform_(-self.embedding_range, self.embedding_range))
        self.rel = torch.nn.Parameter(
            torch.empty(nrelation, hidden_dim).uniform_(-self.embedding_range, self.embedding_range))

    def score(self, h, r, t):
        """Plausibility of positive triples ``(B,)``."""
        return self.gamma - torch.norm(self.ent[h] + self.rel[r] - self.ent[t], p=1, dim=-1)

    def tail_scores(self, h, r, tails):
        """Plausibility over candidate tails ``(B, K)``."""
        h_ = self.ent[h].unsqueeze(1)
        r_ = self.rel[r].unsqueeze(1)
        t_ = self.ent[tails]
        return self.gamma - torch.norm(h_ + r_ - t_, p=1, dim=-1)


# ------------------------------------------------------------------ KnowledgeGraph

def _nomic(names: list[str], model: str = "nomic-embed-text") -> dict[str, np.ndarray]:
    """Default embed_fn: ollama nomic embeddings, cached per string."""
    import urllib.request
    out = {}
    for n in names:
        req = urllib.request.Request(
            "http://localhost:11434/api/embeddings",
            data=json.dumps({"model": model, "prompt": n}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            out[n] = np.array(json.loads(r.read())["embedding"])
    return out


class KnowledgeGraph:
    """Client-side knowledge graph.

    Owns entities, triples, adjacency (fact edges weight = co-occurrence,
    synonymy edges weight = string-embedding cosine), and the TransE model.
    Retrieval (``recall``) is HippoRAG-style: anchors -> PPR -> ranked facts.
    """

    def __init__(self, triples=(), hidden_dim: int = 32, gamma: float = 8.0,
                 embed_fn=None, tau: float = 0.85, damping: float = 0.85):
        self.hidden_dim, self.gamma = hidden_dim, gamma
        self.embed_fn = embed_fn          # names -> {name: vector}; None = offline
        self.tau, self.damping = tau, damping
        self.triples: list[Triple] = []
        self.entities: list[str] = []      # canonical, insertion order = owned set
        self.adj: dict[str, dict[str, float]] = {}   # undirected fact edges
        self.syn: dict[str, dict[str, float]] = {}   # undirected synonymy edges
        self.model: TransE | None = None
        self.ids: dict[str, int] = {}      # entity -> registry row (set by pull)
        self.registry: dict[str, int] = {}
        self._trained_rels: set[str] = set()
        self._rel_index: dict[str, int] = {}   # predicate -> row, first-seen order
        if triples:
            self.add(triples)

    # ---- data ------------------------------------------------------------
    def add(self, triples) -> None:
        """Append triples; grow the entity set; bump fact-edge weights."""
        for t in triples:
            t = t if isinstance(t, Triple) else Triple(*t)
            self.triples.append(t)
            for a, b in ((t.subject, t.object), (t.object, t.subject)):
                self.adj.setdefault(a, {})
                self.adj[a][b] = self.adj[a].get(b, 0.0) + 1.0
            for e in (t.subject, t.object):
                if e not in self.entities:
                    self.entities.append(e)

    def refresh_synonyms(self) -> None:
        """Synonymy edges among entity names: embed cosine > tau (HippoRAG)."""
        self.syn = {}
        self._syn_count = len(self.entities)
        if self.embed_fn is None or len(self.entities) < 2:
            return
        embs = self.embed_fn(self.entities)
        names = list(embs)
        X = np.stack([embs[n] for n in names])
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        S = X @ X.T
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if S[i, j] > self.tau:
                    a, b, w = names[i], names[j], float(S[i, j])
                    self.syn.setdefault(a, {})[b] = w
                    self.syn.setdefault(b, {})[a] = w

    # ---- federated round ---------------------------------------------------
    def pull(self, E_g: torch.Tensor, registry: dict[str, int],
             R_lex: dict[str, torch.Tensor] | None = None) -> None:
        """Adopt the broadcast geometry: resize to the registry, then copy.

        ``R_lex`` (optional): shared lexicon relation rows, adopted the same
        way entity rows are. In TransE both clients' relations act on the
        SAME entity space, so relation rows are comparable across clients —
        that is what makes verb sharing meaningful. Adopted rows are marked
        readout-eligible; without local triples for them they receive no
        gradient and stay as broadcast.
        """
        self.registry = dict(registry)
        self.ids = {e: registry[e] for e in self.entities if e in registry}
        n = E_g.size(0)
        if self.model is None:
            self.model = TransE(n, max(len(self._rel_ids()), 1), self.hidden_dim, self.gamma)
        if self.model.ent.size(0) != n:
            extra = torch.empty(max(n - self.model.ent.size(0), 0), self.hidden_dim)
            extra.uniform_(-self.model.embedding_range, self.model.embedding_range)
            self.model.ent = torch.nn.Parameter(torch.cat([self.model.ent.data, extra]))
            self.model.ent.data[:E_g.size(0)] = E_g
        else:
            self.model.ent.data.copy_(E_g)
        if R_lex:
            for p in R_lex:
                if p not in self._rel_index:
                    self._rel_index[p] = len(self._rel_index)
            self._ensure_rel(len(self._rel_index))
            for p, row in R_lex.items():
                self.model.rel.data[self._rel_index[p]] = row
            self._trained_rels |= set(R_lex)

    def _rel_ids(self) -> dict[str, int]:
        """Predicate -> row, assigned in first-seen order (indices never shift).

        Sorted assignment would renumber already-trained relation rows when a
        new predicate sorts before existing ones, aliasing learned vectors.
        """
        for t in self.triples:
            if t.predicate not in self._rel_index:
                self._rel_index[t.predicate] = len(self._rel_index)
        return dict(self._rel_index)

    def _ensure_rel(self, n_rel: int) -> None:
        m = self.model
        if m is None or m.rel.size(0) >= n_rel:
            return
        extra = torch.empty(n_rel - m.rel.size(0), m.rel.size(1))
        extra.uniform_(-m.embedding_range, m.embedding_range)
        m.rel = torch.nn.Parameter(torch.cat([m.rel.data, extra]))

    def train(self, epochs: int = 5, neg_size: int = 32, lr: float = 1e-2,
              adv_temp: float = 1.0) -> list[float]:
        """Local self-adversarial TransE over own triples. Returns per-epoch losses."""
        rel_ids = self._rel_ids()
        self._ensure_rel(len(rel_ids))
        pos = torch.tensor([[self.ids[s], rel_ids[p], self.ids[o]]
                            for s, p, o in map(lambda t: t.key(), self.triples)
                            if s in self.ids and o in self.ids])
        if pos.numel() == 0:
            return []
        m = self.model
        assert m is not None, "pull() must run before train()"
        hr2t: dict[tuple[int, int], set[int]] = {}
        for (h, r, t_) in pos.tolist():
            hr2t.setdefault((h, r), set()).add(t_)

        opt = torch.optim.Adam(m.parameters(), lr=lr)
        losses = []
        for _ in range(epochs):
            h, r, t = pos.unbind(1)
            neg = torch.randint(0, m.ent.size(0), (pos.size(0), neg_size))
            mask = torch.zeros_like(neg, dtype=torch.bool)
            for i in range(pos.size(0)):
                for true_tail in hr2t[(int(h[i]), int(r[i]))]:
                    mask[i] |= neg[i] == true_tail
            # ponytail: all-masked row would NaN in softmax; fine while true tails
            # per (h,r) << neg_size, revisit if KGs grow dense
            neg_score = m.tail_scores(h, r, neg).masked_fill(mask, float("-inf"))
            weights = torch.softmax(neg_score * adv_temp, dim=1).detach()
            neg_loss = (weights * F.logsigmoid(-neg_score)).sum(dim=1)
            pos_loss = F.logsigmoid(m.score(h, r, t))
            loss = -(pos_loss.mean() + neg_loss.mean()) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        self._trained_rels = set(rel_ids)
        return losses

    def entity_rows(self) -> dict[str, torch.Tensor]:
        """The entire uplink payload: one row per owned, registered entity."""
        if self.model is None:
            return {}
        return {c: self.model.ent[self.ids[c]].detach().clone() for c in self.ids}

    def lexicon_rows(self, predicates) -> dict[str, torch.Tensor]:
        """Uplink for the shared strategic lexicon: only these verb rows leave."""
        if self.model is None:
            return {}
        rel_ids = self._rel_ids()
        return {p: self.model.rel[rel_ids[p]].detach().clone()
                for p in predicates if p in rel_ids}

    # ---- retrieval (HippoRAG-style) -----------------------------------------
    def _graph(self) -> dict[str, dict[str, float]]:
        g = {n: dict(nbrs) for n, nbrs in self.adj.items()}
        for a, nbrs in self.syn.items():
            for b, w in nbrs.items():
                g.setdefault(a, {})[b] = w
                g.setdefault(b, {})[a] = w
        return g

    def _seeds(self, step_triples) -> dict[str, float]:
        """Anchors = endpoints of the current step's triples (weight 1.0 each).
        Local PPR is name-based, so no registry is needed for seeding; the
        registry/ids only gate the model readout."""
        return {e: 1.0 for t in step_triples for e in (t.subject, t.object)}

    def ppr(self, seeds: dict[str, float], iters: int = 20) -> dict[str, float]:
        """Personalized PageRank (numpy power iteration; dangling -> personalization)."""
        g = self._graph()
        nodes = sorted(set(self.entities) | set(seeds) | set(g))
        if not nodes or not seeds:
            return {}
        idx = {n: i for i, n in enumerate(nodes)}
        e = np.zeros(len(nodes))
        for s, w in seeds.items():
            if s in idx:
                e[idx[s]] += w
        if e.sum() == 0:
            return {}
        e /= e.sum()
        W = np.zeros((len(nodes),) * 2)
        for s, nbrs in g.items():
            tot = sum(nbrs.values())
            if tot <= 0:
                continue
            for t, w in nbrs.items():
                W[idx[t], idx[s]] += w / tot
        dangling = W.sum(axis=0) < 1e-12
        p = e.copy()
        for _ in range(iters):
            dm = p[dangling].sum()
            p = (1 - self.damping) * e + self.damping * (W @ p + dm * e)
        return {nodes[i]: float(p[i]) for i in range(len(nodes))}

    def _infer_facts(self, seeds: dict[str, float]) -> dict[tuple[str, str, str], float]:
        """TransE completion over trained private relations, seeded by anchors."""
        rel_ids = self._rel_ids()
        out: dict[tuple[str, str, str], float] = {}
        if self.model is None or not self._trained_rels:
            return out
        inv = {i: n for n, i in self.registry.items()}
        tails = torch.arange(self.model.ent.size(0))
        for name, h in self.ids.items():
            if seeds.get(name, 0) <= 0:
                continue
            for p, r in rel_ids.items():
                if p not in self._trained_rels:
                    continue
                sc = self.model.tail_scores(torch.tensor([h]), torch.tensor([r]), tails)[0]
                sc[h] = float("-inf")                       # never read out a self-loop
                c = max(float(sc.detach().max()), 0.0) / self.gamma
                if c > 0.3:
                    out[(name, p, inv[int(sc.argmax())])] = min(c, 1.0)
        return out

    def query(self, step_triples, k: int = 8, readout: bool = True) -> list[Triple]:
        """Situation -> ranked facts (own triples by PPR mass + TransE readout)."""
        scores = self.ppr(self._seeds(step_triples))
        if not scores:
            return []
        top = max(scores.values()) or 1.0
        facts: dict[tuple[str, str, str], float] = {}
        for t in self.triples:
            c = (scores.get(t.subject, 0.0) + scores.get(t.object, 0.0)) / 2 / top
            if c > 0:
                facts[t.key()] = max(facts.get(t.key(), 0.0), min(c, 1.0))
        if readout:
            facts.update(self._infer_facts(scores))
        best = sorted(facts.items(), key=lambda kv: -kv[1])[:k]
        return [Triple(s, p, o, c) for (s, p, o), c in best]

    def recall(self, step_triples, k: int = 8, readout: bool = True) -> str:
        """Situation -> text block of relevant knowledge for the prompt ('' if none)."""
        if getattr(self, "_syn_count", -1) != len(self.entities):
            self.refresh_synonyms()
        return "\n".join(f"({t.subject}, {t.predicate}, {t.object}) conf {t.confidence:.2f}"
                         for t in self.query(step_triples, k, readout))

    def __str__(self) -> str:
        """Static debug dump — pure state view, never retrieves."""
        syn_edges = sum(len(nbrs) for nbrs in self.syn.values()) // 2
        fact_edges = sum(len(nbrs) for nbrs in self.adj.values()) // 2
        state = ("none" if self.model is None else
                 "trained" if self._trained_rels else "untrained")
        lines = [f"KnowledgeGraph: {len(self.entities)} entities, {len(self.triples)} triples, "
                 f"{fact_edges} fact edges, {syn_edges} synonymy edges, model={state}"]
        lines += [f"  ({t.subject}, {t.predicate}, {t.object}) conf {t.confidence:.2f}"
                  for t in self.triples]
        return "\n".join(lines)


def demo():
    """Self-check: adjacency, PPR on a hand graph, synonymy (stub embed),
    pull/train/readout round-trip."""
    import torch

    kg = KnowledgeGraph([("observer_0", "detects", "target_1"),
                         ("target_1", "located_in", "zone_2_1"),
                         ("zone_2_1", "near", "base")])
    # 1. adjacency bookkeeping (undirected, weight = co-occurrence)
    assert kg.adj["observer_0"]["target_1"] == 1.0 and kg.adj["target_1"]["observer_0"] == 1.0
    assert kg.entities == ["observer_0", "target_1", "zone_2_1", "base"]

    # 2. PPR down the chain: mass decays with distance from the seed (the seed's
    #    neighbor target_1 may legitimately outrank the seed — two in-edges), total = 1
    s = kg.ppr({"observer_0": 1.0})
    assert s["target_1"] > s["zone_2_1"] > s["base"], s
    assert s["observer_0"] > s["base"], s
    assert abs(sum(s.values()) - 1.0) < 1e-6, sum(s.values())

    # 3. synonymy links from a stub embed ("goal" == "target")
    kg2 = KnowledgeGraph([("drone_0", "near", "goal"), ("observer_0", "detects", "target")],
                         embed_fn=lambda names: {n: np.array(v) for n, v in {
                             "goal": [1, 0], "target": [1, 0],
                             "drone_0": [0, 1], "observer_0": [-1, 0]}.items()}, tau=0.5)
    kg2.refresh_synonyms()
    assert "target" in kg2.syn.get("goal", {}), kg2.syn
    s2 = kg2.ppr({"drone_0": 1.0})
    assert s2.get("target", 0) > 0, "mass must flow through the synonymy edge"

    # 4. federated round-trip: adopt geometry, train, read out a completion
    registry = {e: i for i, e in enumerate(kg.entities)}
    torch.manual_seed(0)
    E_g = torch.empty(len(registry), 32).uniform_(-0.3, 0.3)
    kg.pull(E_g, registry)
    losses = kg.train(epochs=10)
    assert losses[-1] < losses[0], losses
    kg._trained_rels = {"detects"}  # isolate the readout to one trained relation
    facts = kg.query([Triple("observer_0", "detects", "target_1")], k=4)
    assert any(f.key() == ("observer_0", "detects", "target_1") for f in facts), facts
    b = kg.recall([Triple("observer_0", "detects", "target_1")])
    assert "conf" in b and b.count("\n") <= 3, b
    assert str(kg).startswith("KnowledgeGraph: 4 entities") and "detects" in str(kg)

    # 5. relation rows are stable under new predicates (sorted assignment would
    #    shift indices and alias trained rows; the regression that crashed a run)
    before = kg._rel_ids()
    kg.add([("base", "a_new_predicate", "target_1")])
    after = kg._rel_ids()
    assert all(after[p] == i for p, i in before.items()), (before, after)
    assert len(after) == len(before) + 1 and after["a_new_predicate"] == len(before)
    kg._ensure_rel(len(after))
    assert kg.model is not None and kg.model.rel.size(0) >= len(after)

    print(f"knowledge demo ok: ppr chain ok, synonymy ok, "
          f"loss {losses[0]:.3f}->{losses[-1]:.3f}, recall={b!r}"[:200])


if __name__ == "__main__":
    demo()
