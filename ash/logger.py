from __future__ import annotations

import logging
import os

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"

_QUIET_LIBS = ("LiteLLM", "litellm", "httpx", "httpcore", "urllib3", "openai")


def setup_logging(debug: bool = False) -> None:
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
    return logging.getLogger(name)
