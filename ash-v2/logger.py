"""Central logging: stdlib only, configured once.

Debug mode (detailed logs) has two inputs — the operator override wins:

- ``ASH_DEBUG=1`` forces debug on, ``ASH_DEBUG=0`` forces it off,
- otherwise the ``debug`` argument decides (wired to the ``debug`` Hydra
  flag in v2, handy as ``debug=true``; also useful in REPL/tests).

Normal mode shows ``INFO`` and above from ``ash.*``; debug mode drops the
``ash.*`` floor to ``DEBUG``. Noisy third-party loggers (litellm, httpx,
...) stay at ``WARNING`` either way — debug mode is for our code, not theirs.
"""
from __future__ import annotations

import logging
import os

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"

_QUIET_LIBS = ("LiteLLM", "litellm", "httpx", "httpcore", "urllib3", "openai")


def setup_logging(debug: bool = False) -> None:
    """Configure the root handler once; safe to call repeatedly."""
    env = os.environ.get("ASH_DEBUG", "").lower()
    if env in ("1", "true", "yes"):
        debug = True
    elif env in ("0", "false", "no"):
        debug = False
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
        root.addHandler(handler)
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    for name in _QUIET_LIBS:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Module logger: ``log = get_logger(__name__)`` at module top."""
    return logging.getLogger(name)
