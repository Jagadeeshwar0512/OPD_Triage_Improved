"""Explicit opt-in for the development-selected research checkpoint."""

import json
from functools import lru_cache

from .model import Adapter
from .text import OUT
from .train import load


@lru_cache(maxsize=1)
def candidate():
    name = json.loads((OUT / "selection.json").read_text())["chosen"]
    if name not in {"basic", "hybrid", "hybrid-focal", "char"}:
        raise ValueError("Unknown candidate")
    return Adapter(load(OUT / (name + "-candidate.pt")))
