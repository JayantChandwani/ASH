from __future__ import annotations

import re

from ash.kg import Triple

CLICK = "click["
ASIN = re.compile(r"\(([A-Za-z0-9_]+)\)")
PRICE = re.compile(r"Price:\s*\$([\d,]+(?:\.\d{1,2})?)")
RATING = re.compile(r"Rating:\s*([^\[\]]+?)\s*(?:\[SEP\]|$)")
BUDGET = re.compile(r"(?:price lower than|under|below|less than)\s*\$?([\d,]+(?:\.\d+)?)")
RESULT_PRICE = re.compile(r"^\$([\d,]+(?:\.\d{1,2})?)(?:\s+to\s+\$?[\d,]+(?:\.\d{1,2})?)?$")
PRODUCT_ID = re.compile(r"^[a-z0-9]{10}$")
OPTIONS_START = re.compile(r"\s+with\s+(?=[a-z][a-z ]{0,20}:)")
OPTION = re.compile(r"^([a-z][a-z ]{0,20}):\s*(.+)$")
BUDGET_TAIL = re.compile(r",?\s*(?:and\s+)?price lower than .*$")
PHRASE_SPLIT = re.compile(r",\s*|\s+with\s+")
TASK = "task"
BOILERPLATE = frozenset({
    "back to search", "< prev", "prev", "next >", "description", "features",
    "reviews", "attributes", "buy now", "search", "webshop",
})
LEAD = re.compile(r"^(?:find me|i need|i want|i am looking for|looking for)\s+")


def read_observation(observation: dict) -> list[Triple]:
    text = observation.get("observation", "")
    product = observation.get("product") or None
    facts: list[Triple] = []

    if "Instruction:" in text:
        facts += read_instruction(_instruction_part(text))

    if product:
        facts += read_product(text, product, observation.get("actions") or ())
    else:
        facts += read_results(text)
    return facts


def _instruction_part(text: str) -> str:
    tail = text.split("Instruction:", 1)[1].strip()
    if tail.startswith("[SEP]"):
        tail = tail[len("[SEP]"):].strip()
    for stop in ("\n\n", "[SEP]"):
        tail = tail.split(stop, 1)[0]
    return tail.strip()


def read_results(text: str) -> list[Triple]:
    facts: list[Triple] = []
    pending: str | None = None
    for part in (p.strip() for p in text.split("[SEP]")):
        if len(part) == 10 and PRODUCT_ID.match(part.lower()):
            pending = part.upper()
            continue
        price = RESULT_PRICE.match(part)
        if price is None or pending is None:
            continue
        facts.append(Triple(pending, "PRICE", price.group(1).replace(",", "")))
        pending = None
    return facts


def read_product(text: str, product: str, actions=()) -> list[Triple]:
    facts: list[Triple] = []
    price = PRICE.search(text)
    if price:
        facts.append(Triple(product, "PRICE", price.group(1).replace(",", "")))
    rating = RATING.search(text)
    if rating:
        facts.append(Triple(product, "RATING", rating.group(1).strip()))
    clickable = {a[len(CLICK):-1].strip().lower() for a in actions
                 if a.lower().startswith(CLICK) and a.endswith("]")}
    name: str | None = None
    for part in (p.strip() for p in text.split("[SEP]")):
        if not part:
            continue
        if part.lower() in clickable:
            if name:
                facts.append(Triple(product, "OFFERS", option_text(name, part)))
            continue
        name = part if _plausible_name(part) else None
    return facts


def _plausible_name(text: str) -> bool:
    lowered = text.lower()
    if lowered in BOILERPLATE:
        return False
    if PRICE.search(text) or RATING.search(text) or ASIN.search(text):
        return False
    return not (len(text) == 10 and PRODUCT_ID.match(lowered))


def option_text(name: str, value: str) -> str:
    return " ".join(f"{name}: {value}".lower().split())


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
            facts.append(Triple(TASK, "OPTION", option_text(option.group(1).strip(),
                                                            option.group(2).strip())))
    for phrase in PHRASE_SPLIT.split(wanted):
        phrase = phrase.strip()
        if phrase and phrase != "and":
            facts.append(Triple(TASK, "WANTS", phrase))
    return facts


def write_observation(observation: dict) -> str:
    return observation.get("observation", "")


def demo():
    def keys(text: str, product: str | None = None, actions=()) -> set[tuple[str, str, str]]:
        return {t.key() for t in read_observation(
            {"agent": "buyer", "product": product, "observation": text, "actions": list(actions)})}

    results = ("Back to Search [SEP] Page 1 (Total results: 50) [SEP] Next > [SEP] "
               "B09D4L5H3V [SEP] 3dRose Social Butterfly (cgb_349228_1) [SEP] $44.99 [SEP] "
               "B09NPML43M [SEP] Womens Short Sleeve Tops [SEP] $1.01 to $1.74 [SEP] "
               "B09KLQLLT2 [SEP] Long Sleeve Shirt [SEP] $10.5")
    assert keys(results) == {("B09D4L5H3V", "PRICE", "44.99"),
                             ("B09NPML43M", "PRICE", "1.01"),
                             ("B09KLQLLT2", "PRICE", "10.5")}, keys(results)

    view = ("Page 2 (Total results: 50) [SEP] B08K7LDM7Q [SEP] $17.99 [SEP] "
            "B08K7LDM7R [SEP] $4.00")
    assert keys(view) == {("B08K7LDM7Q", "PRICE", "17.99"),
                          ("B08K7LDM7R", "PRICE", "4.00")}, \
        "the buyer's view gives the same price facts as the searcher's full results page"

    page = ("Back to Search [SEP] < Prev [SEP] "
            "3dRose Funny Saying (B08K7LDM7Q) [SEP] size [SEP] 18 x 18-inch [SEP] "
            "20\"x20\" [SEP] Price: $17.99 [SEP] Rating: N.A. [SEP] Description [SEP] "
            "Features [SEP] Reviews [SEP] Buy Now")
    actions = ("click[back to search]", "click[< prev]", "click[18 x 18-inch]",
               "click[20\"x20\"]", "click[buy now]", "click[description]")
    assert keys(page, "B08K7LDM7Q", actions) == {
        ("B08K7LDM7Q", "PRICE", "17.99"),
        ("B08K7LDM7Q", "RATING", "N.A."),
        ("B08K7LDM7Q", "OFFERS", "size: 18 x 18-inch"),
        ("B08K7LDM7Q", "OFFERS", 'size: 20"x20"')}, keys(page, "B08K7LDM7Q", actions)

    bare = ("Back to Search [SEP] < Prev [SEP] Plain Mug [SEP] Price: $44.99 [SEP] "
            "Rating: N.A. [SEP] Description [SEP] Buy Now")
    assert keys(bare, "B08K7LDM7Q", actions) == {
        ("B08K7LDM7Q", "PRICE", "44.99"), ("B08K7LDM7Q", "RATING", "N.A.")}, \
        "a product with no clickable options gives no OFFERS, and never a FEATURE"
    assert not any(r == "FEATURE" for _s, r, _o in keys(page, "B08K7LDM7Q", actions))

    assert keys(page) == set() or all(r != "OFFERS" for _s, r, _o in keys(page)), \
        "no product id means no product facts"
    guarded = keys("Instruction: [SEP] Find me a red mug [SEP] Back to Search "
                   "[SEP] Page 1 (Total results: 50) [SEP] B09D4L5H3V [SEP] $4.00")
    assert guarded == {("task", "WANTS", "a red mug"), ("B09D4L5H3V", "PRICE", "4.00")}, \
        "the instruction ends at the page separator, whichever way the page is laid out"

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
    print("webshop extractor demo ok: prices from a results page and a product page, offers "
          "as name and value, no features, and wants, options and budget from the instruction")


if __name__ == "__main__":
    demo()
