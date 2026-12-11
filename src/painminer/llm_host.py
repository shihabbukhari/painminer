"""The model in skill mode is the Claude session that runs Pain Miner.

`painminer collect` writes the items to read; Claude (in Claude Code, Cowork or any agent with a
shell) writes its extractions to `claude/pains.jsonl`; `painminer build` reads them through this
client. Every quote Claude returns is still verified verbatim against the source item, so a
paraphrase is dropped exactly as it would be from the API. Items Claude did not cover fall back to
the rule-based extractor, and every other task (filter, clustering names, personas) is rule-based.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from painminer.cost import CostTracker
from painminer.llm_offline import OfflineLLM

HOST_DIR = "claude"
HOST_FILE = "pains.jsonl"
THEMES_TODO = "THEMES.md"
THEMES_FILE = "themes.json"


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
        run_dir: Path | None = None,
    ) -> None:
        super().__init__(tracker, products=products)
        self.extractions = extractions
        self.run_dir = run_dir
        self.covered = 0
        self.fallback = 0
        self.themes_named_by_claude = False

    def _task_name_themes(self, p: dict[str, Any]) -> dict[str, Any]:
        """Rule-based names, unless Claude named these exact clusters in claude/themes.json."""
        default = super()._task_name_themes(p)
        if self.run_dir is None:
            return default
        clusters = p["clusters"]
        sig = cluster_signature(clusters)
        folder = self.run_dir / HOST_DIR
        folder.mkdir(parents=True, exist_ok=True)
        (folder / THEMES_TODO).write_text(
            render_theme_todo(p.get("topic", ""), clusters, sig), encoding="utf-8"
        )
        path = folder / THEMES_FILE
        if not path.exists():
            return default
        try:
            named = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return default
        if named.get("signature") != sig:
            return default
        ids = {int(c["id"]) for c in clusters}
        themes: list[dict[str, Any]] = []
        used: set[int] = set()
        for t in named.get("themes") or []:
            cids = [int(c) for c in t.get("cluster_ids") or [] if int(c) in ids - used]
            if not cids or not str(t.get("name") or "").strip():
                continue
            used.update(cids)
            themes.append({**t, "cluster_ids": cids})
        # Clusters Claude skipped keep their rule-based names.
        themes += [t for t in default["themes"] if t["cluster_ids"][0] not in used]
        self.themes_named_by_claude = True
        return {"themes": themes}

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


def cluster_signature(clusters: list[dict[str, Any]]) -> str:
    raw = json.dumps([[c["id"], sorted(c.get("pains") or [])] for c in clusters], sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def render_theme_todo(topic: str, clusters: list[dict[str, Any]], sig: str) -> str:
    out = [
        f"# Name the themes · topic: {topic}",
        "",
        "Pain Miner grouped the verified pains into the clusters below. Write "
        f"claude/{THEMES_FILE} and run `painminer build` again:",
        "",
        "```json",
        '{"signature": "' + sig + '", "themes": [{"cluster_ids": [0], "name": "...", '
        '"summary": "...", "wish_summary": "...", "sentiment": "frustrated", '
        '"build_first": "..."}]}',
        "```",
        "",
        "- name: 3 to 8 words saying what hurts, in the users' terms (e.g. \"Per-seat pricing "
        'punishes occasional users"). No product names unless the theme is about one product.',
        "- summary: one or two plain sentences. wish_summary: what they want instead, or "
        '"No clear wish stated." sentiment: angry, frustrated or resigned.',
        "- build_first: one sentence on what to build for this pain, for the audience named "
        "in the run, grounded in what the pains ask for. Specific, not a template.",
        "- Put two cluster ids in one theme only if they are clearly the same problem. "
        "A cluster that mixes unrelated pains: name it after its largest group.",
        "- Keep the signature exactly as written; it ties the names to these clusters.",
        "",
    ]
    for c in clusters:
        prods = ", ".join(str(x[0]) for x in (c.get("products") or [])[:4])
        out.append(
            f"## Cluster {c['id']} · {c.get('size', len(c['pains']))} pains"
            + (f" · products: {prods}" if prods else "")
        )
        out += [f"- {x}" for x in c["pains"][:25]]
        out.append("")
    return "\n".join(out)
