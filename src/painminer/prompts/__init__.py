"""Versioned prompt files. Each file starts with a ``# version: N`` line."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib import resources


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    text: str


@cache
def load_prompt(name: str) -> Prompt:
    raw = resources.files(__package__).joinpath(f"{name}.txt").read_text(encoding="utf-8")
    first, _, rest = raw.partition("\n")
    version = 1
    if first.startswith("# version:"):
        version = int(first.split(":", 1)[1].strip())
    else:
        rest = raw
    return Prompt(name=name, version=version, text=rest.strip())


def prompt_versions() -> dict[str, int]:
    names = [
        "discover",
        "filter",
        "extract",
        "name_themes",
        "synthesize",
        "ask",
        "personas",
        "ideas",
        "compare",
    ]
    return {n: load_prompt(n).version for n in names}
