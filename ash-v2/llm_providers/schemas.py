"""Response schemas for structured LLM output.

``triple_schema`` is the main one: it forces replies into knowledge-triple
shape ``{"object1", "relation", "object2"}`` where ``relation`` can only be
one of the caller-supplied global relations — the model cannot emit any
other keyword there, by construction (strict guided decoding).
"""
from __future__ import annotations


def triple_schema(relations: list[str]) -> dict:
    """JSON Schema for one triple; ``relations`` is the closed relation set."""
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
