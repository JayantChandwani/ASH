from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch
from rapidfuzz.distance import JaroWinkler

from ash.logger import get_logger

log = get_logger(__name__)

FUZZY_CUT = 0.91


def numbers_in(word: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", word))


def clean(name: str) -> str:
    return re.sub(r"\d+", lambda m: str(int(m.group())), re.sub(r"[^a-z0-9]", "", name.lower()))


def type_words(name: str) -> str:
    spaced = re.sub(r"[_\-#()]+", " ", name)
    return " ".join(re.sub(r"\d+", " ", spaced).lower().split())


def embed_text(name: str) -> str:
    return clean(type_words(name)) or clean(name) or name


@dataclass
class Slot:
    prototype: torch.Tensor | None
    mass: float = 0.0
    label: str = ""
    label_emb: torch.Tensor | None = None
    aliases: dict[str, int] = field(default_factory=dict)
    source: str = ""
    numbers: tuple[int, ...] = ()


class ConceptStore:

    def __init__(self, attach_distance: float = 0.25, fuzzy_cut: float | None = FUZZY_CUT):
        self.attach_distance = attach_distance
        self.fuzzy_cut = fuzzy_cut
        self.slots: list[Slot] = []
        self.slot_of_word: dict[str, int] = {}

    @staticmethod
    def distance(a: torch.Tensor, b: torch.Tensor) -> float:
        denom = (torch.norm(a) * torch.norm(b)).clamp_min(1e-9)
        return float(1 - (a @ b) / denom)

    def nearest(self, emb: torch.Tensor,
                numbers: tuple[int, ...] | None = None) -> tuple[int | None, float]:
        best, best_d = None, float("inf")
        for i, s in enumerate(self.slots):
            if s.prototype is None or (numbers is not None and s.numbers != numbers):
                continue
            d = self.distance(emb, s.prototype)
            if d < best_d:
                best, best_d = i, d
        return best, best_d

    def attach_to(self, idx: int, emb: torch.Tensor | None, word: str,
                  weight: float = 1.0) -> None:
        s = self.slots[idx]
        if emb is not None and s.prototype is not None:
            emb = emb.detach().float()
            s.prototype = (s.mass * s.prototype + weight * emb) / (s.mass + weight)
        s.mass += weight
        s.aliases[word] = s.aliases.get(word, 0) + 1
        self.slot_of_word.setdefault(word, idx)
        self._relabel(idx)

    def attach_or_mint(self, emb: torch.Tensor | None, word: str,
                       source: str = "", weight: float = 1.0) -> int:
        if word in self.slot_of_word:
            idx = self.slot_of_word[word]
            self.attach_to(idx, emb, word, weight)
            return idx
        spelled = self._spelled(word) if self.attach_distance > 0 else None
        if spelled is not None:
            self.attach_to(spelled, emb.detach().float() if emb is not None else None, word, weight)
            return spelled
        if emb is None:
            return self._mint(None, word, source, weight)
        emb = emb.detach().float()
        idx, d = self.nearest(emb, numbers_in(word))
        if idx is None or d > self.attach_distance:
            return self._mint(emb, word, source, weight)
        self.attach_to(idx, emb, word, weight)
        return idx

    def _spelled(self, word: str) -> int | None:
        numbers, key, kind = numbers_in(word), clean(word), clean(type_words(word))
        same = [(i, s) for i, s in enumerate(self.slots) if s.numbers == numbers]
        for i, slot in same:
            if any(clean(alias) == key for alias in slot.aliases):
                return i
        if self.fuzzy_cut is None:
            return None
        best, best_score = None, self.fuzzy_cut
        for i, slot in same:
            score = max(JaroWinkler.similarity(kind, clean(type_words(alias)))
                        for alias in slot.aliases)
            if score >= best_score:
                best, best_score = i, score
        return best

    def _mint(self, emb: torch.Tensor | None, word: str, source: str, weight: float) -> int:
        copy = emb.clone() if emb is not None else None
        self.slots.append(Slot(prototype=copy, mass=weight, label=word, label_emb=copy,
                               aliases={word: 1}, source=source,
                               numbers=numbers_in(word)))
        self.slot_of_word[word] = len(self.slots) - 1
        log.debug("mint slot %d label=%r", len(self.slots) - 1, word)
        return len(self.slots) - 1

    def _relabel(self, idx: int) -> None:
        s = self.slots[idx]
        if s.label_emb is None or s.prototype is None:
            return
        if self.distance(s.prototype, s.label_emb) <= self.attach_distance:
            return
        top = max(s.aliases, key=lambda w: s.aliases[w])
        if top != s.label:
            log.debug("relabel slot %d %r -> %r", idx, s.label, top)
            s.label = top

    def render(self, idx: int) -> str:
        s = self.slots[idx]
        top = sorted(s.aliases, key=lambda w: -s.aliases[w])[:3]
        return f"slot {idx}: {s.label!r} aliases={top} mass={s.mass:.1f}"


def demo():
    same = torch.ones(8)
    store = ConceptStore(attach_distance=0.5)
    mug_1 = store.attach_or_mint(same, "mug 1")
    assert store.attach_or_mint(same, "mug 2") != mug_1, \
        "identical embeddings never merge two instances with different numbers"
    assert store.attach_or_mint(same, "Mug_#01") == mug_1, \
        "numbers are compared as integers, so format noise still merges"
    assert store.attach_or_mint(same, "mug") not in (mug_1, store.slot_of_word["mug 2"]), \
        "a name without a number never joins a numbered instance"
    assert store.attach_or_mint(same, "cup 1") == mug_1, \
        "same number and close embedding still merge"
    assert store.attach_or_mint(-same, "desk 1") != mug_1, \
        "same number but a far embedding stays apart"

    far = torch.eye(8)
    ladder = ConceptStore(attach_distance=0.18)
    counter = ladder.attach_or_mint(far[0], "countertop 1")
    assert ladder.attach_or_mint(far[1], "Countertop_#01") == counter, \
        "rung 1: equal after cleaning, whatever the embedding says"
    assert ladder.attach_or_mint(far[2], "countretop 1") == counter, \
        "rung 2: a typo is caught by spelling, whatever the embedding says"
    sofa = ladder.attach_or_mint(far[3], "sofa 1")
    assert ladder.attach_or_mint(far[3] * 0.99 + far[4] * 0.01, "couch 1") == sofa, \
        "rung 3: a paraphrase is caught by meaning"
    assert ladder.attach_or_mint(far[5], "desk 1") not in (counter, sofa), \
        "a name that matches on no rung is a new entity"
    assert ladder.attach_or_mint(far[0], "countertop 2") != counter, \
        "the number guard applies to every rung"
    exact = ConceptStore(attach_distance=0.0)
    first = exact.attach_or_mint(None, "countertop 1")
    assert exact.attach_or_mint(None, "Countertop_#01") != first, \
        "with attach_distance 0 names must be identical: the without-alignment setting"
    no_spelling = ConceptStore(attach_distance=0.18, fuzzy_cut=None)
    kept = no_spelling.attach_or_mint(far[0], "countertop 1")
    assert no_spelling.attach_or_mint(far[2], "countretop 1") != kept, \
        "fuzzy_cut None turns rung 2 off"
    assert embed_text("Countertop_#1") == "countertop" and embed_text("COUNTER-TOP-01") == "countertop"
    assert clean("Mug_#01") == clean("mug 1") == "mug1"

    people = ConceptStore(attach_distance=0.5)
    cheryl = people.attach_or_mint(same, "Cheryl")
    assert people.attach_or_mint(same, "cheryl") == cheryl, \
        "names without numbers are matched by embedding alone, as before"
    assert numbers_in("stove burner 2") == (2,) and numbers_in("Countertop_#1") == (1,)
    assert numbers_in("mp3 player 4") == (3, 4) and numbers_in("desk") == ()
    print("concepts demo ok: global alignment is a ladder (cleaned names, then spelling, then "
          "meaning), instance numbers must match on every rung, and attach_distance 0 keeps "
          "exact names")


if __name__ == "__main__":
    demo()
