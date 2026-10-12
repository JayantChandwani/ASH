from __future__ import annotations


def triple_schema(relations: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "object1": {"type": "string"},
            "relation": {"type": "string", "enum": list(relations)},
            "object2": {"type": "string"},
        },
        "required": ["object1", "relation", "object2"],
        "additionalProperties": False,
    }
