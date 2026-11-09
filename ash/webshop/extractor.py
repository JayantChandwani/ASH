from __future__ import annotations

import re

from ash.kg import Triple

ASIN = re.compile(r"\(([A-Za-z0-9_]+)\)")
PRICE = re.compile(r"Price:\s*\$([\d,]+\.\d\d)")
RATING = re.compile(r"Rating:\s*([^\[\]]+?)\s*(?:\[SEP\]|$)")
BUDGET = re.compile(r"(?:under|below|less than)\s*\$?([\d,]+(?:\.\d\d)?)")
TASK = "task"
BOILERPLATE = frozenset({
    "back to search", "< prev", "prev", "next >", "description", "features",
    "reviews", "buy now", "search", "webshop",
})
STOPWORDS = frozenset({
    "find", "slim", "fit", "machine", "wash", "with", "that", "this", "have",
    "looking", "need", "want", "please", "under", "below", "less", "than",
})


def _asin(observation: dict) -> str | None:
    return observation.get("product") or None


def read_observation(observation: dict) -> list[Triple]:
    text = observation.get("observation", "")
    product = _asin(observation)
    facts: list[Triple] = []

    if "Instruction:" in text:
        goal = text.split("Instruction:", 1)[1]
        for word in re.findall(r"[a-z]{4,}", goal.lower()):
            if word not in STOPWORDS:
                facts.append(Triple(TASK, "WANTS", word))
        money = BUDGET.search(goal.lower())
        if money:
            facts.append(Triple(TASK, "BUDGET", money.group(1).replace(",", "")))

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

    goal = ("Instruction: Find me slim fit, machine wash women's jumpsuits with "
            "short sleeve under $40")
    goal_facts = keys(goal)
    assert ("task", "WANTS", "women") in goal_facts, goal_facts
    assert ("task", "WANTS", "jumpsuits") in goal_facts
    assert ("task", "BUDGET", "40") in goal_facts, goal_facts
    assert not any(f[2] in STOPWORDS for f in goal_facts), "filler words are not wants"

    assert write_observation({"observation": page}) == page
    assert re.findall(r"\$([\d,]+\.\d\d)", "Price: $1,299.00") == ["1,299.00"]
    print("webshop extractor demo ok: price, rating and features from a real product page, "
          "and wants and budget from the instruction")


if __name__ == "__main__":
    demo()
