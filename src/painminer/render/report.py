"""Render report.md, the written research memo."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from painminer.analysis import product_stats
from painminer.models import Pain, Theme
from painminer.run_io import RunData


def env() -> Environment:
    e = Environment(
        loader=PackageLoader("painminer.render", "templates"),
        autoescape=select_autoescape(enabled_extensions=("html",), default_for_string=False),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    e.filters["md"] = md_escape
    e.filters["pct"] = lambda v: f"{v:.0%}"
    e.filters["one"] = lambda v: f"{v:.1f}"
    e.filters["plural"] = lambda n, word: f"{n:,} {word}{'' if n == 1 else 's'}"
    e.filters["theme_name"] = lambda tid, by_id: by_id[tid].name if tid in by_id else tid
    return e


def md_escape(text: str) -> str:
    """Keep user text from breaking Markdown tables and quotes."""
    return " ".join(str(text).split()).replace("|", "\\|")


def threads_used(rd: RunData) -> list[dict[str, Any]]:
    by_thread: dict[str, list[Pain]] = defaultdict(list)
    for p in rd.pains:
        by_thread[p.thread_id].append(p)
    rows = []
    for _tid, ps in sorted(by_thread.items(), key=lambda kv: len(kv[1]), reverse=True):
        first = ps[0]
        link = first.permalink
        if first.source == "reddit" and "/comments/" in link:
            parts = link.rstrip("/").split("/")
            # .../r/<sub>/comments/<id>/<slug>/<comment_id> -> thread link
            if len(parts) >= 9:
                link = "/".join(parts[:8]) + "/"
        rows.append({"link": link, "community": first.display_community, "pains": len(ps)})
    return rows


def report_context(rd: RunData) -> dict[str, Any]:
    themes: list[Theme] = rd.themes
    by_id = {t.id: t for t in themes}
    products = product_stats(rd.pains, themes)
    syn = rd.synthesis
    ranked = sorted(themes, key=lambda t: t.score, reverse=True)
    findings = list(syn.findings) if syn else []
    stats = rd.meta.stats
    return {
        "meta": rd.meta,
        "stats": stats,
        "themes": themes,
        "ranked": ranked,
        "by_id": by_id,
        "syn": syn,
        "findings": findings[:5],
        "products": products,
        "wtp_quotes": _signal_quotes(rd.pains, "willingness_to_pay_signal"),
        "switch_quotes": _signal_quotes(rd.pains, "switching_signal"),
        "threads": threads_used(rd),
        "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        "communities": sorted({p.display_community for p in rd.pains}),
        "plan": rd.plan,
        "extra": rd.extra,
        "pz": rd.extra.get("personalize"),
    }


def _signal_quotes(pains: list[Pain], attr: str, k: int = 6) -> list[Pain]:
    ps = [p for p in pains if p.verified and getattr(p, attr)]
    ps.sort(key=lambda p: (p.severity, p.relevance), reverse=True)
    out, seen = [], set()
    for p in ps:
        if p.thread_id not in seen:
            seen.add(p.thread_id)
            out.append(p)
        if len(out) >= k:
            break
    return out


def render_report(rd: RunData, path: Path | None = None) -> Path:
    out = path or rd.path / "report.md"
    text = env().get_template("report.md.j2").render(**report_context(rd))
    out.write_text(text, encoding="utf-8")
    return out
