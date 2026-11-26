from __future__ import annotations

import re

from ash.kg import Triple

ASIN = re.compile(r"\(([A-Za-z0-9_]+)\)")
PRICE = re.compile(r"Price:\s*\$([\d,]+\.\d\d)")
RATING = re.compile(r"Rating:\s*([^\[\]]+?)\s*(?:\[SEP\]|$)")
BUDGET = re.compile(r"(?:price lower than|under|below|less than)\s*\$?([\d,]+(?:\.\d+)?)")
OPTIONS_START = re.compile(r"\s+with\s+(?=[a-z][a-z ]{0,20}:)")
OPTION = re.compile(r"^([a-z][a-z ]{0,20}):\s*(.+)$")
BUDGET_TAIL = re.compile(r",?\s*(?:and\s+)?price lower than .*$")
PHRASE_SPLIT = re.compile(r",\s*|\s+with\s+")
TASK = "task"
BOILERPLATE = frozenset({
    "back to search", "< prev", "prev", "next >", "description", "features",
    "reviews", "buy now", "search", "webshop",
})
LEAD = re.compile(r"^(?:find me|i need|i want|i am looking for|looking for)\s+")


def _asin(observation: dict) -> str | None:
    return observation.get("product") or None


def read_observation(observation: dict) -> list[Triple]:
    text = observation.get("observation", "")
    product = _asin(observation)
    facts: list[Triple] = []

    if "Instruction:" in text:
        facts += read_instruction(text.split("Instruction:", 1)[1].split("\n\n", 1)[0])

    if product:
        price = PRICE.search(text)
        if price:
            facts.append(Triple(product, "PRICE", price.group(1).replace(",", "")))
        rating = RATING.search(text)
        if rating:
            facts.append(Triple(product, "RATING", rating.group(1).strip()))
        for segment in text.split("[SEP]"):
            cleaned = segment.strip().rstrip(".").strip()
            if not cleaned or cleaned.lower() in BOILERPLATE:
                continue
            if PRICE.search(cleaned) or RATING.search(cleaned) or ASIN.search(cleaned):
                continue
            facts.append(Triple(product, "FEATURE", cleaned))
    return facts


def read_instruction(goal: str) -> list[Triple]:
    goal = " ".join(goal.lower().split()).rstrip(".")
    facts: list[Triple] = []
    money = BUDGET.search(goal)
    if money:
        facts.append(Triple(TASK, "BUDGET", money.group(1).replace(",", "")))
    rest = LEAD.sub("", BUDGET_TAIL.sub("", goal)).strip()
    start = OPTIONS_START.search(rest)
    wanted, options = (rest[:start.start()], rest[start.end():]) if start else (rest, "")
    for clause in re.split(r",\s*and\s+", options) if options else []:
        option = OPTION.match(clause.strip())
        if option:
            facts.append(Triple(TASK, "OPTION", f"{option.group(1).strip()}: "
                                                 f"{option.group(2).strip()}"))
    for phrase in PHRASE_SPLIT.split(wanted):
        phrase = phrase.strip()
        if phrase and phrase != "and":
            facts.append(Triple(TASK, "WANTS", phrase))
    return facts


def write_observation(observation: dict) -> str:
    return observation.get("observation", "")


def demo():
    def keys(text: str, product: str | None = None) -> set[tuple[str, str, str]]:
        return {t.key() for t in read_observation(
            {"agent": "shopper", "product": product, "observation": text})}

    page = ("Back to Search [SEP] < Prev [SEP] 3dRose Social Butterfly (cgb_349228_1) [SEP] "
            "Price: $44.99 [SEP] Rating: N.A. [SEP] Description [SEP] Features [SEP] "
            "Reviews [SEP] Buy Now")
    assert keys(page, "cgb_349228_1") == {
        ("cgb_349228_1", "PRICE", "44.99"),
        ("cgb_349228_1", "RATING", "N.A.")}, keys(page, "cgb_349228_1")

    features = ("Back to Search [SEP] < Prev [SEP] Includes: 1 15oz mug [SEP] "
                "4 soft coasters [SEP] 1 Biscotti cookie")
    assert keys(features, "cgb_349228_1") == {
        ("cgb_349228_1", "FEATURE", "Includes: 1 15oz mug"),
        ("cgb_349228_1", "FEATURE", "4 soft coasters"),
        ("cgb_349228_1", "FEATURE", "1 Biscotti cookie")}, keys(features, "cgb_349228_1")

    assert keys(page) == set(), "no product id means no product facts"

    shirts = keys("Instruction: Find me machine wash men's dress shirts with polyester "
                  "heathers, classic fit with color: baby blue, and fit type: youth, and "
                  "size: 2t, and price lower than 50.00 dollars")
    assert shirts == {("task", "WANTS", "machine wash men's dress shirts"),
                      ("task", "WANTS", "polyester heathers"),
                      ("task", "WANTS", "classic fit"),
                      ("task", "OPTION", "color: baby blue"),
                      ("task", "OPTION", "fit type: youth"),
                      ("task", "OPTION", "size: 2t"),
                      ("task", "BUDGET", "50.00")}, shirts
    art = keys("Instruction: Find me ready hang wall art with solid wood for living room "
               "with color: turtles and african american couple, and size: 16x20 inch, and "
               "price lower than 50.00 dollars")
    assert ("task", "OPTION", "color: turtles and african american couple") in art, art
    assert ("task", "WANTS", "solid wood for living room") in art, art
    plain = keys("Instruction: Find me light weight, easy carry underwater photography with "
                 "aluminum alloy, and price lower than 50.00 dollars")
    assert plain == {("task", "WANTS", "light weight"),
                     ("task", "WANTS", "easy carry underwater photography"),
                     ("task", "WANTS", "aluminum alloy"),
                     ("task", "BUDGET", "50.00")}, plain
    assert keys("Instruction: Find me a red mug under $40") >= {("task", "BUDGET", "40")}

    assert write_observation({"observation": page}) == page
    assert re.findall(r"\$([\d,]+\.\d\d)", "Price: $1,299.00") == ["1,299.00"]
    print("webshop extractor demo ok: price, rating and features from a real product page, "
          "and wants, options and budget from the instruction")


if __name__ == "__main__":
    demo()
