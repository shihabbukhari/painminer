"""`painminer compare A B C`: side-by-side complaint comparison of named products."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from painminer import schemas
from painminer.analysis import theme_of
from painminer.llm import LLMClient, LLMRequest
from painminer.models import CATEGORIES
from painminer.prompts import load_prompt
from painminer.run_io import RunData, write_json

COMPLAINT_SHAPES = (
    "{p} problems",
    "hate {p}",
    "{p} alternative",
    "switching from {p}",
    "{p} too expensive",
    "{p} frustrated",
)


def compare_queries(products: list[str]) -> list[str]:
    qs = [shape.format(p=p) for p in products for shape in COMPLAINT_SHAPES]
    qs += [f"{a} vs {b}" for i, a in enumerate(products) for b in products[i + 1 :]]
    return qs[:25]


def compare_stats(rd: RunData, products: list[str]) -> list[dict[str, Any]]:
    tmap = theme_of(rd.themes)
    names = {t.id: t.name for t in rd.themes}
    out = []
    for prod in products:
        ps = [
            p
            for p in rd.pains
            if p.verified and any(x.lower() == prod.lower() for x in p.products_mentioned)
        ]
        cats: Counter[str] = Counter(p.category for p in ps)
        worst = sorted(ps, key=lambda p: (p.severity, p.relevance), reverse=True)
        quotes, seen = [], set()
        for p in worst:
            if p.thread_id not in seen:
                seen.add(p.thread_id)
                quotes.append(
                    {"quote": p.quote, "link": p.permalink, "community": p.display_community}
                )
            if len(quotes) >= 3:
                break
        out.append(
            {
                "name": prod,
                "mentions": len(ps),
                "severity_avg": round(sum(p.severity for p in ps) / len(ps), 2) if ps else 0.0,
                "switching": sum(p.switching_signal for p in ps),
                "categories": {c: cats.get(c, 0) for c in CATEGORIES},
                "top_themes": Counter(names[tmap[p.id]] for p in ps if p.id in tmap).most_common(4),
                "quotes": quotes,
            }
        )
    return out


async def compare(
    rd: RunData, products: list[str], llm: LLMClient, model: str
) -> tuple[dict[str, Any], Path]:
    stats = compare_stats(rd, products)
    import json

    req = LLMRequest(
        stage="synthesize",
        task="compare",
        model=model,
        system=load_prompt("compare").text,
        user="Products (JSON):\n" + json.dumps(stats, indent=1),
        schema=schemas.COMPARE,
        max_tokens=4_000,
        effort="medium",
        expected_output_tokens=1_200,
        payload={"products": stats, "categories": list(CATEGORIES)},
    )
    res = await llm.run_one(req)
    texts = {r["product"]: r for r in (res.data or {}).get("products", [])} if res.ok else {}
    for s in stats:
        t = texts.get(s["name"], {})
        s["headline"] = t.get("headline", "")
        s["strengths_by_absence"] = t.get("strengths_by_absence", "")
        s["worst_categories"] = (
            t.get("worst_categories")
            or [c for c, n in sorted(s["categories"].items(), key=lambda kv: -kv[1]) if n][:3]
        )
    data = {
        "products": stats,
        "categories": list(CATEGORIES),
        "verdict": (res.data or {}).get("verdict", "") if res.ok else "",
    }
    write_json(rd.data / "compare.json", data)
    path = rd.path / "compare.md"
    path.write_text(render_md(rd, data), encoding="utf-8")
    return data, path


def render_md(rd: RunData, data: dict[str, Any]) -> str:
    prods = data["products"]
    lines = [
        f"# Compare: {' vs. '.join(p['name'] for p in prods)}",
        "",
        data.get("verdict", ""),
        "",
        "*Complaint volume partly reflects popularity. Shares below are within each "
        "product's own complaints.*",
        "",
        "| Category | " + " | ".join(p["name"] for p in prods) + " |",
        "|---|" + "---:|" * len(prods),
    ]
    for c in data["categories"]:
        cells = [
            f"{100 * p['categories'][c] / p['mentions']:.0f}%" if p["mentions"] else "–"
            for p in prods
        ]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append("| **complaints** | " + " | ".join(str(p["mentions"]) for p in prods) + " |")
    for p in prods:
        lines += [
            "",
            f"## {p['name']}",
            "",
            p.get("headline", ""),
            "",
            f"- Average severity {p['severity_avg']:.1f}/5 · {p['switching']} switching signals",
            "- Top themes: " + ", ".join(f"{n} ({c})" for n, c in p["top_themes"]),
            f"- {p.get('strengths_by_absence', '')}",
            "",
        ]
        lines += [
            f'> "{q["quote"]}" · {q["community"]} · [source]({q["link"]})\n' for q in p["quotes"]
        ]
    return "\n".join(lines)
