"""Graphiti's edge-invalidation rule as a live sharing mode.

A contradicting fact does not overwrite the old one: the older edge gets an invalid-at
round and stops being searchable, so the store keeps what used to be true. `experiments/
memory` imports the rule from here, so the offline replay and the live arm share it.
"""
