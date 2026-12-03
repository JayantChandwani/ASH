"""Mem0's memory update rule as a live sharing mode.

The rule is Mem0's: ten similar stored facts, one model call per new fact, and an
ADD / UPDATE / DELETE / NONE reply that acts on the listed ids only. `experiments/memory`
imports it from here, so the offline replay test and the live arm cannot drift apart.
"""
