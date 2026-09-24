"""Compatibility shim: FedE v2 moved to the ``fede`` package. Kept so
checkpoints pickled from the old module path still unpickle."""
from ash.fede.server import FedServer     # noqa: F401  (pickle path: ash.fl.server)
