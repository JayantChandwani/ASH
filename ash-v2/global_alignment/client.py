"""Federated alignment client: local names -> shared concepts.

Holds a local ``KGStore`` (own vocabulary), a frozen sentence encoder
(injected ``encode_fn``: ``[names] -> {name: vector}``), and a trainable
head mapping encodings onto the K shared concepts. The concept table itself
lives on the server; the client only keeps the broadcast copy (frozen).

``concept_map`` is the current name->concept assignments. Values are hard
indices (``{name: idx}``) or soft distributions (``{name: [p_0, ...]}``);
it starts empty — nothing is anchored upfront — and fills in as assignments
are confirmed (protocol input today, mined agreement later). Only mapped
entries train the head, via one soft-target loss covering both forms.

What leaves the client: expected relation edges — per triple, the outer
product of its endpoints' gen_global_map distributions, tagged with the relation
index — never names, weights, or gradients.
"""
from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from ash.fl.client import FLClient
from ash.global_alignment.relations import RELATIONS
from ash.kg import KGStore
from ash.logger import get_logger

log = get_logger(__name__)

_REL_INDEX = {r: i for i, r in enumerate(RELATIONS)}


class AlignmentClient(FLClient):
    """One agent's alignment client (E-step: fit head, submit expected edges)."""

    def __init__(self, name: str, store: KGStore,
                 encode_fn: Callable[[list[str]], dict[str, torch.Tensor]],
                 n_concepts: int, concept_dim: int = 32,
                 lr: float = 1e-2, concept_map: dict | None = None,
                 seed: int | None = None):
        self.name = name
        self.store = store
        self.encode_fn = encode_fn
        self.n_concepts = n_concepts
        self.concept_dim = concept_dim
        self.lr = lr
        self.concept_map = dict(concept_map or {})
        self.seed = seed  # fixed head init; same seed = same mapping function
        self._enc_cache: dict[str, torch.Tensor] = {}
        self.concept_table: torch.Tensor | None = None  # broadcast copy, frozen
        self.scorer_state: dict | None = None   # broadcast copy, frozen (used next)
        self.relation_matrices: dict[int, torch.Tensor] = {}  # broadcast G[r], frozen
        self.refined: dict[str, torch.Tensor] | None = None  # per-round working state
        self.head = self._new_head(len(self._encode(name)))

    def _new_head(self, enc_dim: int) -> nn.Module:
        if self.seed is not None:
            with torch.random.fork_rng():
                torch.manual_seed(self.seed)
                return self._fresh_head(enc_dim)
        return self._fresh_head(enc_dim)

    def _fresh_head(self, enc_dim: int) -> nn.Module:
        head = nn.Sequential(nn.Linear(enc_dim, enc_dim), nn.ReLU(),
                             nn.Linear(enc_dim, self.n_concepts))
        self.opt = torch.optim.Adam(head.parameters(), lr=self.lr)
        return head

    def _encode(self, name: str) -> torch.Tensor:
        if name not in self._enc_cache:
            self._enc_cache[name] = self.encode_fn([name])[name]
        return self._enc_cache[name]

    def gen_global_map(self, name: str) -> torch.Tensor:
        """Local name -> concept distribution (soft; sums to 1). The single
        mapping entry point: training targets, submissions, and any future
        consumers all read this distribution, never a hard slot."""
        with torch.no_grad():
            probs = torch.softmax(
                self.head(self._encode(name).unsqueeze(0)), dim=-1)
        return probs.squeeze(0)

    def receive(self, frame: dict) -> None:
        """Adopt the server frame (table + scorer + matrices, all frozen)."""
        if frame["n_concepts"] != self.n_concepts:
            self.n_concepts = frame["n_concepts"]
            self.head = self._new_head(len(self._encode(self.name)))
        self.concept_table = frame["concept_table"].detach().clone()
        self.scorer_state = {k: v.detach().clone()
                             for k, v in frame["scorer"].items()}
        self.relation_matrices = {r: G.detach().clone()
                                  for r, G in frame["relation_matrices"].items()}
        self.refined = None  # new frame -> old refinement is stale

    def _target_tensors(self) -> list[tuple[str, torch.Tensor]]:
        """concept_map entries -> normalized distributions (hard or soft)."""
        items = []
        for n, c in self.concept_map.items():
            if isinstance(c, int):
                if 0 <= c < self.n_concepts:
                    t = torch.zeros(self.n_concepts)
                    t[c] = 1.0
                    items.append((n, t))
                continue
            try:
                t = torch.as_tensor(c, dtype=torch.float32)
            except (TypeError, ValueError):
                continue
            if (t.shape == (self.n_concepts,) and bool((t >= 0).all())
                    and float(t.sum()) > 0):
                items.append((n, t / t.sum()))
        return items

    def fit(self, epochs: int = 5, *args, **kwargs) -> list[float]:
        """E-step: soft cross-entropy of head logits against concept_map."""
        known = self._target_tensors()
        if not known:
            return []
        enc = torch.stack([self._encode(n) for n, _ in known])
        targets = torch.stack([t for _, t in known])
        losses = []
        for _ in range(epochs):
            loss = -(targets * F.log_softmax(self.head(enc), dim=-1)).sum(-1).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            losses.append(float(loss.detach()))
        log.debug("%s fit: %.4f -> %.4f over %d epochs",
                  self.name, losses[0], losses[-1], epochs)
        return losses

    def refine(self, lambda_sem: float = 1.0, lambda_rel: float = 0.0,
               *args, **kwargs) -> dict[str, torch.Tensor]:
        """Combine head (semantic) and global-structure (relational) evidence.

        Per entity: ``combined = λ_sem·head_probs + λ_rel·rel_scores``,
        linearly renormalized (no exp-sharpening: uncertainty is preserved,
        and λ_rel=0 reproduces the head distributions exactly). Relational
        scores flow through the global matrices: as subject,
        ``G[r] @ p_neighbor``; as object, ``G[r].t() @ p_neighbor``.
        Lambdas are per-round runner inputs, never baked into weights.
        """
        entities = self.store.entities
        head_p = {e: self.gen_global_map(e) for e in entities}
        scores = {e: torch.zeros(self.n_concepts) for e in entities}
        if lambda_rel != 0:
            for t in self.store.triples:
                r = _REL_INDEX.get(t.predicate)
                G = self.relation_matrices.get(r) if r is not None else None
                if G is None:
                    continue
                scores[t.subject] += G @ head_p[t.object]
                scores[t.object] += G.t() @ head_p[t.subject]
        refined = {}
        for e in entities:
            combined = lambda_sem * head_p[e] + lambda_rel * scores[e]
            total = float(combined.sum())
            refined[e] = combined / total if total > 0 else head_p[e]
        self.refined = refined
        return refined

    def distill(self, epochs: int = 5) -> list[float]:
        """Train the head toward the current refined distributions (consensus
        learning). Runner's choice when to call: with λ_rel=0 refinement is
        self-output, so distilling then only sharpens overconfidence."""
        if not self.refined:
            return []
        names = list(self.refined)
        enc = torch.stack([self._encode(n) for n in names])
        targets = torch.stack([self.refined[n] for n in names])
        losses = []
        for _ in range(epochs):
            loss = -(targets * F.log_softmax(self.head(enc), dim=-1)).sum(-1).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            losses.append(float(loss.detach()))
        return losses

    def promote(self, threshold: float = 0.4) -> int:
        """Mine confident refined placements into ``concept_map`` (soft targets).

        Only fills unmapped entities; existing entries never change (stable).
        Returns the number of newly mined entries.
        """
        if not self.refined:
            return 0
        n = 0
        for e, p in self.refined.items():
            if e not in self.concept_map and float(p.max()) >= threshold:
                self.concept_map[e] = p.detach().clone()
                n += 1
        log.debug("%s promote: %d new (threshold %.2f)", self.name, n, threshold)
        return n

    def send(self) -> dict:
        """Expected edges ``(relation_idx, KxK outer product)`` + source tag.

        Built from refined distributions when present, else head output."""
        probs = self.refined if self.refined is not None else {}
        edges = []
        for t in self.store.triples:
            if t.predicate in _REL_INDEX:
                p_s = probs.get(t.subject, self.gen_global_map(t.subject))
                p_o = probs.get(t.object, self.gen_global_map(t.object))
                edges.append((_REL_INDEX[t.predicate], torch.outer(p_s, p_o)))
        log.debug("%s send: %d/%d triples mappable (%s)",
                  self.name, len(edges), len(self.store.triples),
                  "refined" if self.refined is not None else "head")
        return {"source": self.name, "edges": edges}
