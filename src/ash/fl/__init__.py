"""Federated learning package.

Holds the client/server *interfaces* (pure ABCs, dependency-free) plus concrete
implementations under :mod:`ash.fl.simulation` for the in-process HeMAC
testbed. To swap in a proper distributed testbed later, implement the same
interfaces there — nothing else in ASH needs to change.
"""
