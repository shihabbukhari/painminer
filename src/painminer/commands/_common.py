"""Helpers shared by the commands."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from painminer.analysis import theme_of
from painminer.embed import TfidfEmbedder
from painminer.models import Pain
from painminer.run_io import RunData


def theme_brief(rd: RunData) -> list[dict[str, Any]]:
    return [
        {
            "id": t.id,
            "name": t.name,
            "summary": t.summary,
            "wish_summary": t.wish_summary,
            "mentions": t.count,
            "threads": t.unique_threads,
            "severity_avg": t.severity_avg,
            "products": [p for p, _ in t.top_products],
            "wtp": t.wtp_count,
            "switching": t.switching_count,
            "top_user_type": next((u for u in t.user_types if u != "unknown"), ""),
        }
        for t in rd.themes
    ]


def evidence_rows(pains: list[Pain], rd: RunData) -> list[dict[str, Any]]:
    tmap = theme_of(rd.themes)
    names = {t.id: t.name for t in rd.themes}
    return [
        {
            "n": i + 1,
            "pain": p.pain,
            "quote": p.quote,
            "category": p.category,
            "products": p.products_mentioned,
            "user_type": p.user_type,
            "severity": p.severity,
            "theme": names.get(tmap.get(p.id, ""), ""),
            "community": p.display_community,
            "link": p.permalink,
            "id": p.id,
        }
        for i, p in enumerate(pains)
    ]


def render_evidence(rows: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"[{r['n']}] ({r['theme']}; {r['category']}; {', '.join(r['products']) or 'no product'}; "
        f'{r["user_type"]}; severity {r["severity"]}) {r["pain"]}\n    Quote: "{r["quote"]}"'
        for r in rows
    )


def retrieve(rd: RunData, query: str, k: int = 40) -> list[Pain]:
    """Rank verified pains by TF-IDF similarity to the query (cheap, local, no API)."""
    pains = [p for p in rd.pains if p.verified]
    if not pains:
        return []
    texts = [
        f"{p.pain} {p.quote} {' '.join(p.products_mentioned)} {p.user_type} {p.category}"
        for p in pains
    ]
    vecs = TfidfEmbedder().embed([*texts, query])
    sims = vecs[:-1] @ vecs[-1]
    order = np.argsort(-sims)
    picked = [pains[i] for i in order[:k] if sims[i] > 0]
    if len(picked) < min(k, 10):  # weak lexical match: fall back to the most severe pains
        rest = sorted(pains, key=lambda p: p.severity, reverse=True)
        picked += [p for p in rest if p not in picked][: k - len(picked)]
    return picked


def top(counter: Counter[str], n: int = 5) -> list[tuple[str, int]]:
    return counter.most_common(n)
