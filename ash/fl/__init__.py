"""Compatibility shim: the FedE v2 method moved to the `fede` package.

Kept so that checkpoints pickled from the old module paths
(``ash.fl.server.FedServer``, ``ash.fl.client.FedClient``) still unpickle.
New code should import from ``fede`` directly.
"""
from ash.fede.server import FedServer          # noqa: F401
from ash.fede.client import FedClient         # noqa: F401

__all__ = ["FedServer", "FedClient"]
