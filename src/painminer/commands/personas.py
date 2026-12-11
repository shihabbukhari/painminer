"""`painminer personas`: user-type breakdown and evidence-based personas."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from painminer import schemas
from painminer.analysis import theme_of
from painminer.llm import LLMClient, LLMRequest
from painminer.models import Pain
from painminer.prompts import load_prompt
from painminer.run_io import RunData, write_json


def user_type_groups(rd: RunData, samples: int = 8) -> list[dict[str, Any]]:
    tmap = theme_of(rd.themes)
    names = {t.id: t.name for t in rd.themes}
    groups: dict[str, list[Pain]] = defaultdict(list)
    for p in rd.pains:
        if p.verified:
            groups[p.user_type].append(p)
    out = []
    n = 0
    for ut, ps in sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True):
        worst = sorted(ps, key=lambda p: (p.severity, p.relevance), reverse=True)[:samples]
        sample_rows = []
        for p in worst:
            n += 1
            sample_rows.append(
                {"n": n, "pain": p.pain, "quote": p.quote, "link": p.permalink, "id": p.id}
            )
        out.append(
            {
                "user_type": ut,
                "count": len(ps),
                "top_themes": Counter(names[tmap[p.id]] for p in ps if p.id in tmap).most_common(4),
                "top_categories": Counter(p.category for p in ps).most_common(4),
                "products": Counter(x for p in ps for x in p.products_mentioned).most_common(5),
                "wishes": list(dict.fromkeys(p.wish for p in ps if p.wish))[:6],
                "wtp": sum(p.willingness_to_pay_signal for p in ps),
                "switching": sum(p.switching_signal for p in ps),
                "samples": sample_rows,
            }
        )
    return out


def _render_groups(groups: list[dict[str, Any]]) -> str:
    parts = []
    for g in groups:
        lines = [
            f"## {g['user_type']} ({g['count']} pains; {g['wtp']} willingness-to-pay, "
            f"{g['switching']} switching)",
            "Top themes: " + ", ".join(f"{n} ({c})" for n, c in g["top_themes"]),
            "Top categories: " + ", ".join(f"{n} ({c})" for n, c in g["top_categories"]),
            "Products: " + ", ".join(f"{n} ({c})" for n, c in g["products"]),
            "Wishes: " + " | ".join(g["wishes"]),
        ]
        lines += [f'[{s["n"]}] {s["pain"]} Quote: "{s["quote"]}"' for s in g["samples"]]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


async def personas(rd: RunData, llm: LLMClient, model: str) -> tuple[list[dict[str, Any]], Path]:
    groups = user_type_groups(rd)
    req = LLMRequest(
        stage="ask",
        task="personas",
        model=model,
        system=load_prompt("personas").text,
        user=f"Topic: {rd.meta.topic}\n\n{_render_groups(groups)}",
        schema=schemas.PERSONAS,
        max_tokens=6_000,
        effort="medium",
        expected_output_tokens=2_000,
        payload={"groups": groups},
    )
    res = await llm.run_one(req)
    if not res.ok or res.data is None:
        raise RuntimeError(f"Could not build personas: {res.error}")
    by_n = {s["n"]: s for g in groups for s in g["samples"]}
    result = []
    for p in res.data.get("personas", []):
        ev = [by_n[int(i)] for i in p.get("evidence_ids", []) if int(i) in by_n]
        result.append(
            {
                **p,
                "evidence": ev,
                "count": next(
                    (g["count"] for g in groups if g["user_type"] == p.get("user_type")), 0
                ),
            }
        )
    write_json(rd.data / "personas.json", {"breakdown": groups, "personas": result})
    path = rd.path / "personas.md"
    path.write_text(render_md(rd, groups, result), encoding="utf-8")
    return result, path


def render_md(rd: RunData, groups: list[dict[str, Any]], result: list[dict[str, Any]]) -> str:
    total = sum(g["count"] for g in groups) or 1
    lines = [
        f"# Personas: {rd.meta.topic}",
        "",
        "## Who is complaining",
        "",
        "| User type | Pains | Share | Willingness to pay | Switching |",
        "|---|---:|---:|---:|---:|",
    ]
    for g in groups:
        lines.append(
            f"| {g['user_type']} | {g['count']} | {g['count'] / total:.0%} | "
            f"{g['wtp']} | {g['switching']} |"
        )
    lines += ["", "*User types are model estimates from what each author wrote.*", ""]
    for p in result:
        lines += [
            f"## {p['name']}",
            "",
            f"*{p['user_type']} · {p['count']} pains*",
            "",
            p.get("who", ""),
            "",
            "**Goals**",
            "",
        ]
        lines += [f"- {g}" for g in p.get("goals", [])]
        lines += ["", "**Top pains**", ""] + [f"- {x}" for x in p.get("top_pains", [])]
        lines += ["", "**What they want**", ""] + [f"- {x}" for x in p.get("what_they_want", [])]
        lines += ["", f"**Buying signals:** {p.get('buying_signals', '')}", "", "**Evidence**", ""]
        lines += [f'> "{e["quote"]}" · [source]({e["link"]})\n' for e in p["evidence"][:4]]
        lines.append("")
    return "\n".join(lines)
