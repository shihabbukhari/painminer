"""Deterministic aggregates shared by the report, the dashboard and the extra commands."""

from __future__ import annotations

from collections import Counter, defaultdict

from painminer.models import CATEGORIES, Pain, ProductStat, Theme


def canonical_products(pains: list[Pain]) -> dict[str, str]:
    """Map case variants ("clickup", "ClickUp") to the most common spelling."""
    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    for p in pains:
        for pr in p.products_mentioned:
            spellings[pr.lower()][pr] += 1
    return {low: c.most_common(1)[0][0] for low, c in spellings.items()}


def normalize_products(pains: list[Pain]) -> None:
    canon = canonical_products(pains)
    for p in pains:
        p.products_mentioned = list(dict.fromkeys(canon[x.lower()] for x in p.products_mentioned))


def theme_of(themes: list[Theme]) -> dict[str, str]:
    return {pid: t.id for t in themes for pid in t.pain_ids}


def product_stats(pains: list[Pain], themes: list[Theme], top: int = 12) -> list[ProductStat]:
    tmap = theme_of(themes)
    names = {t.id: t.name for t in themes}
    by_prod: dict[str, list[Pain]] = defaultdict(list)
    for p in pains:
        for pr in p.products_mentioned:
            by_prod[pr].append(p)
    out = []
    for name, ps in sorted(by_prod.items(), key=lambda kv: len(kv[1]), reverse=True)[:top]:
        th: Counter[str] = Counter(names[tmap[p.id]] for p in ps if p.id in tmap)
        worst = sorted(ps, key=lambda p: p.severity, reverse=True)
        out.append(
            ProductStat(
                name=name,
                mentions=len(ps),
                severity_avg=round(sum(p.severity for p in ps) / len(ps), 2),
                top_themes=th.most_common(3),
                top_complaints=list(dict.fromkeys(p.pain for p in worst))[:3],
                switching_count=sum(p.switching_signal for p in ps),
            )
        )
    return out


def heatmap(pains: list[Pain], themes: list[Theme], products: list[str]) -> list[list[int]]:
    """Rows = products, columns = themes, values = pain counts."""
    tmap = theme_of(themes)
    col = {t.id: j for j, t in enumerate(themes)}
    row = {p: i for i, p in enumerate(products)}
    grid = [[0] * len(themes) for _ in products]
    for p in pains:
        if p.id not in tmap:
            continue
        for pr in p.products_mentioned:
            if pr in row:
                grid[row[pr]][col[tmap[p.id]]] += 1
    return grid


def category_counts(pains: list[Pain]) -> dict[str, int]:
    c: Counter[str] = Counter(p.category for p in pains)
    return {k: c.get(k, 0) for k in CATEGORIES}


def date_range(pains: list[Pain]) -> tuple[str | None, str | None]:
    months = sorted(p.month for p in pains if p.created_utc)
    return (months[0], months[-1]) if months else (None, None)
