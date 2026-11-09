from __future__ import annotations

import json
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

from ash.logger import get_logger

log = get_logger(__name__)

T = TypeVar("T")


class KnowledgeStore(ABC, Generic[T]):

    def __init__(self, items: Iterable[Any] = ()):
        self._items: list[T] = []
        self.add(items)

    def add(self, items: Iterable[Any], /) -> None:
        self._items.extend(self.coerce(item) for item in items)

    def remove(self, items: Iterable[Any], /) -> None:
        gone = {self.coerce(item) for item in items}
        if gone:
            self._items = [item for item in self._items if item not in gone]

    @property
    def items(self) -> list[T]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    @abstractmethod
    def coerce(self, item: Any) -> T:
        ...

    @abstractmethod
    def snapshot(self) -> dict:
        ...


@dataclass(frozen=True)
class Triple:

    subject: str
    predicate: str
    object: str

    def key(self) -> tuple[str, str, str]:
        return (self.subject, self.predicate, self.object)

    def __str__(self) -> str:
        return f"({self.subject}, {self.predicate}, {self.object})"


def as_triple(t: Triple | tuple) -> Triple:
    return t if isinstance(t, Triple) else Triple(*t)


class KGStore(KnowledgeStore[Triple]):

    def coerce(self, item: Triple | tuple) -> Triple:
        return as_triple(item)

    @property
    def triples(self) -> list[Triple]:
        return self.items

    @property
    def entities(self) -> list[str]:
        return list(dict.fromkeys(e for t in self._items for e in (t.subject, t.object)))

    def snapshot(self) -> dict:
        edges = [{"source": t.subject, "relation": t.predicate, "target": t.object}
                 for t in self._items]
        return {"nodes": [{"id": e, "label": e} for e in self.entities],
                "edges": edges}

    def __str__(self) -> str:
        lines = [f"{type(self).__name__}: {len(self.entities)} entities, "
                 f"{len(self._items)} triples"]
        lines += [f"  {t}" for t in self._items]
        return "\n".join(lines)


class Snapshottable(Protocol):
    def snapshot(self) -> dict: ...


class KGLog:

    def __init__(self, path: str | Path, enabled: bool):
        self.path = Path(path)
        self.enabled = enabled
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")
            log.info("knowledge graph log -> %s", self.path)

    def log_round(self, round_id: int, graphs: Mapping[str, Snapshottable]) -> None:
        if not self.enabled:
            return
        record = {"round": round_id,
                  "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "graphs": {name: graph.snapshot() for name, graph in graphs.items()}}
        with self.path.open("a") as out:
            out.write(json.dumps(record) + "\n")


def read_log(path: str | Path) -> list[dict]:
    rounds = []
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rounds.append(json.loads(line))
        except json.JSONDecodeError as err:
            raise ValueError(f"{path}, line {number}: not valid JSON") from err
    return rounds


def demo():
    store = KGStore([("a", "CONNECTED_TO", "b"), Triple("b", "HAS_STATE", "c")])
    assert len(store) == 2 and store.triples == store.items
    assert store.triples[0] == Triple("a", "CONNECTED_TO", "b")
    assert store.entities == ["a", "b", "c"]
    assert str(store).splitlines() == ["KGStore: 3 entities, 2 triples",
                                       "  (a, CONNECTED_TO, b)",
                                       "  (b, HAS_STATE, c)"]
    store.items.append(Triple("x", "CONNECTED_TO", "y"))
    assert len(store) == 2, "items is a copy"
    store.remove([("a", "CONNECTED_TO", "b"), ("q", "CONNECTED_TO", "z")])
    assert store.triples == [Triple("b", "HAS_STATE", "c")], "absent items are ignored"
    assert store.entities == ["b", "c"]
    store.add([("a", "CONNECTED_TO", "b")])

    class Counting:
        calls = 0

        def snapshot(self) -> dict:
            Counting.calls += 1
            return {"nodes": [], "edges": []}

    with tempfile.TemporaryDirectory() as tmp:
        off_path = Path(tmp) / "off.jsonl"
        KGLog(off_path, enabled=False).log_round(0, {"g": Counting()})
        assert not off_path.exists() and Counting.calls == 0, "disabled log must do nothing"

        grown = KGStore([("drone_0", "HAS_STATE", "charge")])
        on_path = Path(tmp) / "nested" / "on.jsonl"
        on = KGLog(on_path, enabled=True)
        for rd in range(3):
            grown.add([Triple(f"zone_{rd}", "CONNECTED_TO", "map")])
            on.log_round(rd, {"A": grown})

        rounds = read_log(on_path)
        assert [r["round"] for r in rounds] == [0, 1, 2]
        assert [len(r["graphs"]["A"]["edges"]) for r in rounds] == [2, 3, 4], "state grows per round"
        last = rounds[-1]["graphs"]["A"]
        assert last["edges"][1] == {"source": "zone_0", "relation": "CONNECTED_TO",
                                    "target": "map"}
        assert [n["id"] for n in last["nodes"]] == ["drone_0", "charge", "zone_0", "map",
                                                    "zone_1", "zone_2"]

        KGLog(on_path, enabled=True)
        assert read_log(on_path) == [], "a new run starts a fresh file"

    print("kg demo ok: store, entities, str, log off is silent, log on writes per-round state")


if __name__ == "__main__":
    demo()
