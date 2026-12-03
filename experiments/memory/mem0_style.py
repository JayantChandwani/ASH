"""Mem0's update rule, kept here only so the offline replay has the same five arms.

The rule itself lives in `ash.mem0_baseline.memory`, so this module and the live sharing
arm cannot drift apart.
"""
from __future__ import annotations

from ash.mem0_baseline.memory import NEW, SCHEMA, SYSTEM, Mem0StyleMemory, Upload, demo

__all__ = ["NEW", "SCHEMA", "SYSTEM", "Mem0StyleMemory", "Upload", "demo"]

if __name__ == "__main__":
    demo()
