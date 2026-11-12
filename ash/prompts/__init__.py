from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).parent


def load(*parts: str) -> str:
    path = PROMPTS_DIR.joinpath(*parts).with_suffix(".txt")
    if not path.is_file():
        raise FileNotFoundError(f"no prompt file {path}")
    return path.read_text().strip()
