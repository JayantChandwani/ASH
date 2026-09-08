"""Generic stdout suppression for noisy third-party env libraries.

Used by the runners to silence per-step ``print()`` noise from environment
libraries while our own output (and logging) is unaffected. Contains no
environment-specific knowledge: any adapter is responsible for quieting its
own library's *logger* (see ``ash/envs/hemac.py``).
"""

from __future__ import annotations

import contextlib
import os


@contextlib.contextmanager
def quiet_stdout():
    """Silence stdout for the duration of the block (logging unaffected)."""
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        yield
