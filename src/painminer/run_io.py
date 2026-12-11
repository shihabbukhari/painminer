"""Reading and writing a run folder (reports/<slug>-<date>/)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from painminer.models import (
    REDACTED,
    DiscoveryPlan,
    Item,
    Mention,
    Pain,
    RunMeta,
    Synthesis,
    Theme,
)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, BaseModel):
        text = data.model_dump_json(indent=2)
    elif isinstance(data, list) and data and isinstance(data[0], BaseModel):
        text = json.dumps([d.model_dump(mode="json") for d in data], indent=2, ensure_ascii=False)
    else:
        text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    path.write_text(text + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_items(path: Path, items: list[Item], keep_usernames: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            d = it.model_dump(mode="json")
            d["author"] = it.author if keep_usernames and it.author else REDACTED
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")


def read_items(path: Path) -> list[Item]:
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                if d.get("author") == REDACTED:
                    d["author"] = None
                out.append(Item.model_validate(d))
    return out


PAIN_CSV_FIELDS = [
    "id",
    "theme",
    "pain",
    "quote",
    "category",
    "products_mentioned",
    "severity",
    "wish",
    "willingness_to_pay_signal",
    "switching_signal",
    "user_type",
    "community",
    "permalink",
    "created_month",
    "verified",
]


def pain_rows(pains: list[Pain], theme_names: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "id": p.id,
            "theme": theme_names.get(p.id, ""),
            "pain": p.pain,
            "quote": p.quote,
            "category": p.category,
            "products_mentioned": "; ".join(p.products_mentioned),
            "severity": p.severity,
            "wish": p.wish or "",
            "willingness_to_pay_signal": p.willingness_to_pay_signal,
            "switching_signal": p.switching_signal,
            "user_type": p.user_type,
            "community": p.display_community,
            "permalink": p.permalink,
            "created_month": p.month,
            "verified": p.verified,
        }
        for p in pains
    ]


def write_pains_csv(path: Path, pains: list[Pain], themes: list[Theme]) -> None:
    names = {pid: t.name for t in themes for pid in t.pain_ids}
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PAIN_CSV_FIELDS)
        w.writeheader()
        w.writerows(pain_rows(pains, names))


# Optional outputs from follow-up commands, loaded into RunData.extra when present.
EXTRA_FILES = (
    "compare",
    "diff",
    "personas",
    "ideas",
    "personalize",
    "opportunities",
    "language_bank",
)


@dataclass
class RunData:
    """Everything a finished (or partial) run left on disk."""

    path: Path
    meta: RunMeta
    plan: DiscoveryPlan | None = None
    pains: list[Pain] = field(default_factory=list)
    themes: list[Theme] = field(default_factory=list)
    synthesis: Synthesis | None = None
    mentions: list[Mention] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def data(self) -> Path:
        return self.path / "data"


def load_run(path: Path | str) -> RunData:
    p = Path(path)
    meta_path = p / "data" / "run_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{p} is not a Pain Miner run folder (no data/run_meta.json)")
    rd = RunData(path=p, meta=RunMeta.model_validate(read_json(meta_path)))
    d = p / "data"
    if (d / "plan.json").exists():
        rd.plan = DiscoveryPlan.model_validate(read_json(d / "plan.json"))
    if (d / "pains.json").exists():
        rd.pains = [Pain.model_validate(x) for x in read_json(d / "pains.json")]
    if (d / "themes.json").exists():
        rd.themes = [Theme.model_validate(x) for x in read_json(d / "themes.json")]
    if (d / "mentions.json").exists():
        rd.mentions = [Mention.model_validate(x) for x in read_json(d / "mentions.json")]
    if (d / "synthesis.json").exists():
        rd.synthesis = Synthesis.model_validate(read_json(d / "synthesis.json"))
    for name in EXTRA_FILES:
        if (d / f"{name}.json").exists():
            rd.extra[name] = read_json(d / f"{name}.json")
    return rd
