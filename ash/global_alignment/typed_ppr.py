from __future__ import annotations

from collections.abc import Collection

from ash.global_alignment import relations as schema
from ash.global_alignment.ppr import Graph, pagerank
from ash.kg import KGStore, Triple
from ash.logger import get_logger
from ash.retrieval import Retriever, newest, tokens, words

log = get_logger(__name__)

VALUE_SEED = 0.5


class TypedPPRRetriever(Retriever[Triple]):

    def __init__(self, store: KGStore, relations: tuple, damping: float = 0.85,
                 iters: int = 20):
        self.store = store
        self.relations = tuple(relations)
        self.damping = damping
        self.iters = iters

    def entities(self) -> set[str]:
        structural = {r.name for r in self.relations
                      if r.symmetric or r.shared_slot or r.object_entity}
        found = {fact.subject for fact in self.store.triples}
        found |= {fact.object for fact in self.store.triples
                  if fact.predicate in structural}
        return found

    def _graph(self, entities: set[str]) -> Graph:
        graph: Graph = {}
        for fact in self.store.triples:
            if fact.subject not in entities or fact.object not in entities:
                continue
            for source, target in ((fact.subject, fact.object),
                                   (fact.object, fact.subject)):
                graph.setdefault(source, {})[target] = 1.0
        return graph

    def _seeds(self, wanted: set[str], entities: set[str]) -> dict[str, float]:
        seeds: dict[str, float] = {}
        for entity in entities:
            matches = {w for w in words(entity) if not w.isdigit()} & wanted
            if matches:
                seeds[entity] = float(len(matches))
        for fact in self.store.triples:
            if fact.subject not in entities or fact.object in entities:
                continue
            matches = {w for w in words(fact.object) if not w.isdigit()} & wanted
            if matches:
                seeds[fact.subject] = seeds.get(fact.subject, 0.0) + VALUE_SEED * len(matches)
        return seeds

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        if k <= 0:
            return []
        entities = self.entities()
        wanted = tokens(" ".join(terms))
        seeds = self._seeds(wanted, entities) if wanted else {}
        graph = self._graph(entities)
        rank = pagerank(graph, seeds, self.damping, self.iters) if seeds else {}
        scored = []
        for position, fact in enumerate(self.store.triples):
            if fact.subject not in entities:
                continue
            mass = rank.get(fact.subject, 0.0)
            if fact.object in entities:
                mass = (mass + rank.get(fact.object, 0.0)) / 2
            if mass > 0:
                scored.append((mass, position, fact))
        if not scored:
            return newest(self.store.triples, k)
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        log.debug("typed_ppr retrieve %r -> %d facts", sorted(wanted), len(scored))
        return [fact for _, _, fact in scored[:k]]


def demo():
    agentsnet = schema.load("agentsnet")

    def edges(store: KGStore, terms: list[str], k: int = 8) -> list[Triple]:
        return TypedPPRRetriever(store, agentsnet).retrieve(terms, k)

    answers = [Triple(f"m{i}", "HAS_STATE", "Yes") for i in range(12)]
    hub = KGStore([Triple("n0", "CONNECTED_TO", "n1"), Triple("n0", "CONNECTED_TO", "n2"),
                   Triple("n0", "CONNECTED_TO", "n3"), Triple("n1", "CONNECTED_TO", "n4"),
                   Triple("n1", "CONNECTED_TO", "n5"), Triple("n2", "HAS_STATE", "Yes"),
                   *answers])
    asked_yes = edges(hub, ["n0", "n1", "yes"], k=4)
    assert sum(f.predicate == "CONNECTED_TO" for f in asked_yes) >= 3, asked_yes
    assert not any(f.subject.startswith("m") for f in asked_yes), \
        "saying yes starts the walk at the yes nodes, but never walks through Yes"
    yes = edges(hub, ["yes"], k=8)
    assert sum(f.object == "Yes" for f in yes) >= 5 and Triple("n2", "HAS_STATE", "Yes") in yes, \
        "asking for yes finds the nodes that answered yes; a busy neighbour of one also gathers weight"

    near = edges(hub, ["n0", "n1"], k=4)
    assert near and all(fact.predicate == "CONNECTED_TO" for fact in near), near
    assert not any(fact.object == "Yes" for fact in near), "a shared value never ranks"
    assert Triple("m0", "HAS_STATE", "Yes") not in edges(hub, ["n0", "n1"], k=8), \
        "an answer about an unrelated node stays out"

    asked = edges(hub, ["n2"], k=3)
    assert Triple("n2", "HAS_STATE", "Yes") in asked and asked[0] == \
        Triple("n0", "CONNECTED_TO", "n2"), \
        "a value fact surfaces for its own subject; its link to a busy neighbour leads"
    assert edges(hub, ["n0", "n1"], k=1) == [Triple("n0", "CONNECTED_TO", "n1")], \
        "a link between two asked-about entities ranks first"

    alfworld = schema.load("alfworld")
    house = KGStore([Triple("mug 1", "inReceptacle", "desk 1"),
                     Triple("book 1", "inReceptacle", "desk 1"),
                     Triple("mug 1", "isClean", "True")])
    house_retr = TypedPPRRetriever(house, alfworld)
    found = house_retr.retrieve(["desk"], k=3)
    assert Triple("mug 1", "inReceptacle", "desk 1") in found[:2], found
    assert Triple("book 1", "inReceptacle", "desk 1") in found[:2], found
    assert Triple("mug 1", "isClean", "True") in found, "two steps away is still reached"
    assert found.index(Triple("mug 1", "isClean", "True")) > 1, \
        "a fact one step away ranks below the locations themselves"

    busy = KGStore([*[Triple(f"obj {i}", "inReceptacle", "desk 1") for i in range(8)],
                    Triple("desk 1", "opened", "True"),
                    Triple("pen 1", "inReceptacle", "shelf 1")])
    crowded = TypedPPRRetriever(busy, alfworld).retrieve(["desk"], k=4)
    assert crowded[0] == Triple("desk 1", "opened", "True"), \
        "a seed with many neighbours still ranks its own value first"
    assert all(f.object == "desk 1" for f in crowded[1:]), "then what it contains"
    assert Triple("pen 1", "inReceptacle", "shelf 1") not in \
        TypedPPRRetriever(busy, alfworld).retrieve(["desk"], k=10), "unlinked facts stay out"

    single = KGStore([Triple("mug 1", "inReceptacle", "desk 1"),
                      Triple("book 1", "inReceptacle", "shelf 1")])
    digits = TypedPPRRetriever(single, alfworld).retrieve(["mug 1"], k=3)
    assert Triple("book 1", "inReceptacle", "shelf 1") not in digits, \
        "the digit in 'mug 1' never seeds 'desk 1'"
    assert digits == [Triple("mug 1", "inReceptacle", "desk 1")], digits

    assert house_retr.retrieve(["zzz"], k=2) == newest(house.triples, 2), \
        "nothing matches, so the newest facts come back"
    assert house_retr.retrieve(["desk"], k=0) == []
    assert TypedPPRRetriever(KGStore(), alfworld).retrieve(["mug"]) == []

    assert TypedPPRRetriever(KGStore([Triple("Tyler", "CONNECTED_TO", "Cheryl"),
                                      Triple("Tyler", "HAS_STATE", "Yes")]),
                             agentsnet).entities() == {"Tyler", "Cheryl"}, \
        "a symmetric object is an entity, an answer value is not"
    assert TypedPPRRetriever(KGStore([Triple("mug 1", "inReceptacle", "desk 1"),
                                      Triple("mug 1", "holds", "executor"),
                                      Triple("mug 1", "isClean", "True")]),
                             alfworld).entities() == {"mug 1", "desk 1", "executor"}, \
        "shared slots make locations and holders structural"
    assert TypedPPRRetriever(KGStore([Triple("task", "WANTS", "tees"),
                                      Triple("p1", "PRICE", "44.99"),
                                      Triple("p1", "FEATURE", "size: large")]),
                             schema.load("webshop")).entities() == {"p1", "task"}, \
        "webshop has no structural relation, so every object is a value"

    webshop = schema.load("webshop")
    shop = KGStore([Triple("task", "WANTS", "double sided"),
                    Triple("task", "OPTION", 'size: 28" x 28"'),
                    Triple("task", "BUDGET", "50.00"),
                    Triple("b01", "OFFERS", 'size: 28" x 28"'),
                    Triple("b01", "PRICE", "17.99"),
                    Triple("b02", "OFFERS", "size: 18 x 18-inch"),
                    Triple("b02", "PRICE", "9.99"),
                    *[Triple(f"b{i:02d}", "PRICE", "1.00") for i in range(3, 12)]])
    shop_retr = TypedPPRRetriever(shop, webshop)
    assert 'size: 28" x 28"' in shop_retr.entities() and "17.99" not in shop_retr.entities(), \
        "an option value is an entity, a price stays a value"
    wanted = shop_retr.retrieve(["size", "inch"], k=8)
    assert Triple("task", "WANTS", "double sided") in wanted, \
        "from an option on a product page the walk reaches what the task wants"
    assert Triple("task", "BUDGET", "50.00") in wanted, wanted
    assert not any(f.object == "1.00" for f in wanted), "unrelated products stay out"
    goal = shop_retr.retrieve(["double", "sided", "pillow", "50"], k=8)
    assert {Triple("task", "WANTS", "double sided"), Triple("task", "OPTION", 'size: 28" x 28"'),
            Triple("b01", "OFFERS", 'size: 28" x 28"')} <= set(goal), \
        "words of a value start the walk at its subject, and it walks on to matching products"
    assert not any(f.object == "1.00" for f in goal), goal
    off = TypedPPRRetriever(shop, schema.plain(webshop))
    assert off._graph(off.entities()) == {}, \
        "with the properties off nothing links the task to a product"
    assert 'size: 28" x 28"' in shop_retr._graph(shop_retr.entities())["task"]

    flat = TypedPPRRetriever(house, schema.plain(alfworld))
    assert flat.entities() == {"mug 1", "book 1"}, \
        "with the properties off only subjects are entities"
    assert flat.retrieve(["mug"], k=2), "it still answers"
    kitchen = KGStore([Triple("mug 1", "inReceptacle", "desk 1"),
                       *[Triple(f"thing {i}", "inReceptacle", "desk 1") for i in range(8)],
                       Triple("egg 1", "inReceptacle", "fridge 1"),
                       Triple("fridge 1", "opened", "True"),
                       Triple("apple 1", "inReceptacle", "fridge 1"),
                       Triple("mug 1", "isClean", "True")])
    kitchen_top = TypedPPRRetriever(kitchen, alfworld).retrieve(["mug", "fridge"], 8)
    assert set(kitchen_top[:3]) == {Triple("egg 1", "inReceptacle", "fridge 1"),
                                    Triple("fridge 1", "opened", "True"),
                                    Triple("apple 1", "inReceptacle", "fridge 1")}, \
        "an asked-about receptacle's state and contents lead"
    assert kitchen_top[3] == Triple("mug 1", "inReceptacle", "desk 1"), \
        "the asked-about mug's location follows, ahead of the desk's other objects"
    assert sum(f.subject.startswith("thing") for f in kitchen_top) == 4, \
        "the known cost: a busy desk next to a seed fills the remaining places"

    print("typed_ppr demo ok: entities from the schema, walk over structure only, "
          "seeds ignore digits, a matching value seeds its subject at half weight, "
          "values rank by their subject, newest on no match")


if __name__ == "__main__":
    demo()
