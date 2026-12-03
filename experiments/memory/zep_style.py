"""Graphiti's invalidation rule, kept here only so the offline replay has the five arms.

The rule itself lives in `ash.zep_baseline.memory`, so this module and the live sharing
arm cannot drift apart.
"""
from __future__ import annotations

from ash.zep_baseline.memory import SCHEMA, SYSTEM, Upload, ZepStyleMemory, demo

__all__ = ["SCHEMA", "SYSTEM", "Upload", "ZepStyleMemory", "demo"]

if __name__ == "__main__":
    demo()
