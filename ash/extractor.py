"""Compatibility shim: HeMAC extraction moved to ``ash.hemac.extractor``.
Kept so old checkpoints pickled from this module path still unpickle."""
from ash.hemac.extractor import RuleExtractor, Triple, canon, clean, fields, zone_of  # noqa: F401
