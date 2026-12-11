"""The model in skill mode is the Claude session that runs Pain Miner.

`painminer collect` writes the items to read; Claude (in Claude Code, Cowork or any agent with a
shell) writes its extractions to `claude/pains.jsonl`; `painminer build` reads them through this
client. Every quote Claude returns is still verified verbatim against the source item, so a
paraphrase is dropped exactly as it would be from the API. Items Claude did not cover fall back to
the rule-based extractor, and every other task (filter, clustering names, personas) is rule-based.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from painminer.cost import CostTracker
from painminer.llm_offline import OfflineLLM

HOST_DIR = "claude"
HOST_FILE = "pains.jsonl"


def load_host_extractions(run_dir: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Read every claude/*.jsonl file. Returns {item_id: entry} and a list of problems found."""
    out: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    folder = run_dir / HOST_DIR
    for path in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"{path.name}:{n}: not JSON ({e.msg})")
                continue
            if not isinstance(entry, dict) or not entry.get("item_id"):
                problems.append(f"{path.name}:{n}: missing item_id")
                continue
            prev = out.get(str(entry["item_id"]))
            if prev:  # the same item in two files: keep both sets of findings
                for key in ("pains", "praise", "switches"):
                    prev[key] = [*(prev.get(key) or []), *(entry.get(key) or [])]
            else:
                out[str(entry["item_id"])] = entry
    return out, problems


class HostLLM(OfflineLLM):
    name = "host"

    def __init__(
        self,
        extractions: dict[str, dict[str, Any]],
        tracker: CostTracker | None = None,
        products: list[str] | None = None,
    ) -> None:
        super().__init__(tracker, products=products)
        self.extractions = extractions
        self.covered = 0
        self.fallback = 0

    def _task_filter(self, p: dict[str, Any]) -> dict[str, Any]:
        # Claude judges relevance while it reads, so only drop spam and empty items here.
        data = super()._task_filter(p)
        for d in data["decisions"]:
            d["relevant"] = d["relevance"] >= 0.25
        return data

    def _task_extract(self, p: dict[str, Any]) -> dict[str, Any]:
        rule_based = super()._task_extract(p)["items"] if self._needs_fallback(p) else []
        by_local = {x["id"]: x for x in rule_based}
        items_out = []
        for it in p["items"]:
            entry = self.extractions.get(str(it.get("item_id", "")))
            if entry is None:
                self.fallback += 1
                items_out.append(by_local.get(it["id"], {"id": it["id"], "pains": []}))
                continue
            self.covered += 1
            items_out.append(
                {
                    "id": it["id"],
                    "pains": entry.get("pains") or [],
                    "praise": entry.get("praise") or [],
                    "switches": entry.get("switches") or [],
                }
            )
        return {"items": items_out}

    def _needs_fallback(self, p: dict[str, Any]) -> bool:
        return any(str(it.get("item_id", "")) not in self.extractions for it in p["items"])
