"""Stage 6: the strong model writes the memo's summary sections from theme summaries only."""

from __future__ import annotations

import json
from typing import Any

from painminer import schemas
from painminer.llm import LLMClient, LLMRequest
from painminer.llm_offline import OfflineLLM
from painminer.models import Finding, Opportunity, ProductStat, RunStats, Synthesis, Theme
from painminer.prompts import load_prompt


def build_brief(
    topic: str, themes: list[Theme], products: list[ProductStat], stats: RunStats
) -> dict[str, Any]:
    return {
        "topic": topic,
        "stats": {
            "threads": stats.threads,
            "comments": stats.comments,
            "pains_verified": stats.pains_verified,
            "date_range": [stats.date_min, stats.date_max],
        },
        "themes": [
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
                "quotes": [q.quote for q in t.top_quotes[:3]],
            }
            for t in themes
        ],
        "products": [
            {
                "name": p.name,
                "mentions": p.mentions,
                "severity_avg": p.severity_avg,
                "top_theme": p.top_themes[0][0] if p.top_themes else "n/a",
            }
            for p in products
        ],
    }


def _validate(data: dict[str, Any]) -> None:
    if not data.get("one_line_summary"):
        raise ValueError("missing one_line_summary")
    Synthesis.model_validate({**data, "product_notes": {}})


def finalize(data: dict[str, Any], themes: list[Theme]) -> Synthesis:
    """Attach evidence counts computed from the data, never from the model."""
    by_id = {t.id: t for t in themes}
    opps = []
    for o in data.get("opportunities", []):
        ids = [i for i in o.get("theme_ids", []) if i in by_id]
        ts = [by_id[i] for i in ids]
        pains = sum(t.count for t in ts)
        threads = sum(t.unique_threads for t in ts)
        sev = (sum(t.severity_avg * t.count for t in ts) / pains) if pains else 0.0
        opps.append(
            Opportunity(
                title=o.get("title", ""),
                gap=o.get("gap", ""),
                who=o.get("who", ""),
                theme_ids=ids,
                evidence_pains=pains,
                evidence_threads=threads,
                score=round(pains * sev, 1),
            )
        )
    opps.sort(key=lambda o: o.score, reverse=True)
    findings = [
        Finding(
            title=f.get("title", ""),
            detail=f.get("detail", ""),
            theme_ids=[i for i in f.get("theme_ids", []) if i in by_id],
        )
        for f in data.get("findings", [])
    ]
    notes = data.get("product_notes") or []
    if isinstance(notes, list):
        notes = {n["product"]: n["note"] for n in notes if "product" in n}
    return Synthesis(
        one_line_summary=data.get("one_line_summary", ""),
        findings=findings[:5],
        opportunities=opps,
        product_notes=notes,
        wtp_summary=data.get("wtp_summary", ""),
        switching_summary=data.get("switching_summary", ""),
    )


async def synthesize(
    topic: str,
    themes: list[Theme],
    products: list[ProductStat],
    stats: RunStats,
    llm: LLMClient,
    model: str,
) -> Synthesis:
    brief = build_brief(topic, themes, products, stats)
    req = LLMRequest(
        stage="synthesize",
        task="synthesize",
        model=model,
        system=load_prompt("synthesize").text,
        user="Research brief (JSON):\n" + json.dumps(brief, indent=1),
        schema=schemas.SYNTHESIZE,
        max_tokens=10_000,
        effort="medium",
        expected_output_tokens=4_000,
        payload=brief,
        validate=_validate,
    )
    res = await llm.run_one(req)
    data = res.data if res.ok and res.data else (await OfflineLLM().call(req))[0]
    return finalize(data, themes)
