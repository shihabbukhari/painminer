"""`painminer watch`: re-run a topic on a schedule and diff its themes against the last run."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from painminer.embed import TfidfEmbedder
from painminer.models import Theme
from painminer.run_io import RunData, load_run, write_json
from painminer.textutil import slugify

MATCH_THRESHOLD = 0.35
RISING = 1.3
FADING = 0.7


def parse_interval(text: str) -> float:
    """'7d' -> seconds. Supports m, h, d, w."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([mhdw])\s*", text.lower())
    if not m:
        raise ValueError(f"Invalid interval {text!r}; use e.g. 30m, 12h, 7d, 2w")
    n, unit = float(m.group(1)), m.group(2)
    return n * {"m": 60, "h": 3600, "d": 86400, "w": 604800}[unit]


def previous_run(reports_dir: Path, topic: str, exclude: Path | None = None) -> Path | None:
    slug = slugify(topic)
    cands = [
        p
        for p in reports_dir.glob(f"{slug}-*")
        if (p / "data" / "run_meta.json").exists()
        and (exclude is None or p.resolve() != exclude.resolve())
    ]
    cands.sort(key=lambda p: (p / "data" / "run_meta.json").stat().st_mtime)
    return cands[-1] if cands else None


def match_themes(cur: list[Theme], prev: list[Theme]) -> dict[str, str]:
    """Greedy one-to-one matching on TF-IDF similarity of name + summary."""
    if not cur or not prev:
        return {}
    texts = [f"{t.name}. {t.summary}" for t in cur] + [f"{t.name}. {t.summary}" for t in prev]
    v = TfidfEmbedder().embed(texts)
    sims = v[: len(cur)] @ v[len(cur) :].T
    pairs = sorted(
        ((sims[i, j], i, j) for i in range(len(cur)) for j in range(len(prev))), reverse=True
    )
    out: dict[str, str] = {}
    used_c: set[int] = set()
    used_p: set[int] = set()
    for s, i, j in pairs:
        if s < MATCH_THRESHOLD:
            break
        if i in used_c or j in used_p:
            continue
        used_c.add(i)
        used_p.add(j)
        out[cur[i].id] = prev[j].id
    return out


def diff_runs(cur: RunData, prev: RunData) -> dict[str, Any]:
    matches = match_themes(cur.themes, prev.themes)
    pbyid = {t.id: t for t in prev.themes}
    ctot = sum(t.count for t in cur.themes) or 1
    ptot = sum(t.count for t in prev.themes) or 1
    rows: list[dict[str, Any]] = []
    for t in cur.themes:
        share = t.count / ctot
        if t.id not in matches:
            rows.append(
                {
                    "theme": t.name,
                    "status": "new",
                    "share": share,
                    "prev_share": 0.0,
                    "count": t.count,
                    "prev_count": 0,
                }
            )
            continue
        p = pbyid[matches[t.id]]
        pshare = p.count / ptot
        ratio = share / pshare if pshare else float("inf")
        status = "rising" if ratio >= RISING else "fading" if ratio <= FADING else "steady"
        rows.append(
            {
                "theme": t.name,
                "status": status,
                "share": share,
                "prev_share": pshare,
                "count": t.count,
                "prev_count": p.count,
                "prev_name": p.name,
            }
        )
    matched_prev = set(matches.values())
    for p in prev.themes:
        if p.id not in matched_prev:
            rows.append(
                {
                    "theme": p.name,
                    "status": "gone",
                    "share": 0.0,
                    "prev_share": p.count / ptot,
                    "count": 0,
                    "prev_count": p.count,
                }
            )
    order = {"new": 0, "rising": 1, "fading": 2, "gone": 3, "steady": 4}
    rows.sort(key=lambda r: (order[r["status"]], -abs(r["share"] - r["prev_share"])))
    return {"previous_run": prev.path.name, "current_run": cur.path.name, "themes": rows}


def write_diff(cur: RunData, diff: dict[str, Any]) -> Path:
    write_json(cur.data / "diff.json", diff)
    lines = [
        f"# What changed: {cur.meta.topic}",
        "",
        f"Compared **{diff['current_run']}** with **{diff['previous_run']}**. Shares are "
        "each theme's part of all verified pains in that run.",
        "",
        "| Theme | Status | Share now | Share before | Mentions now | Before |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in diff["themes"]:
        lines.append(
            f"| {r['theme']} | {r['status']} | {r['share']:.1%} | {r['prev_share']:.1%} "
            f"| {r['count']} | {r['prev_count']} |"
        )
    path = cur.path / "diff.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def diff_with_previous(cur_dir: Path, reports_dir: Path) -> tuple[dict[str, Any], Path] | None:
    cur = load_run(cur_dir)
    prev_dir = previous_run(reports_dir, cur.meta.topic, exclude=cur_dir)
    if prev_dir is None:
        return None
    diff = diff_runs(cur, load_run(prev_dir))
    return diff, write_diff(cur, diff)
