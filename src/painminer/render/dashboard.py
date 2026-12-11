"""Render dashboard.html: one self-contained file with the run's data inlined as JSON."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from painminer.analysis import category_counts, heatmap, product_stats, theme_of
from painminer.render.report import env
from painminer.run_io import RunData

ECHARTS_URL = "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"
MAX_HEATMAP_PRODUCTS = 12


def safe_json(data: Any) -> str:
    """JSON that is safe to inline in HTML: no ``</script>``, comments or entities can break out."""
    return (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def dashboard_data(rd: RunData) -> dict[str, Any]:
    themes = rd.themes
    tmap = theme_of(themes)
    products = product_stats(rd.pains, themes, top=MAX_HEATMAP_PRODUCTS)
    pnames = [p.name for p in products]
    st = rd.meta.stats
    syn = rd.synthesis
    data: dict[str, Any] = {
        "meta": {
            "topic": rd.meta.topic,
            "version": rd.meta.version,
            "synthetic": rd.meta.synthetic,
            "partial": rd.meta.partial,
            "partial_reason": rd.meta.partial_reason,
            "mode": rd.meta.mode,
            "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        },
        "kpis": {
            "threads": st.threads,
            "comments": st.comments,
            "pains": st.pains_verified,
            "themes": len(themes),
            "verification_rate": round(st.verification_rate, 4),
            "dropped": st.pains_dropped,
            "date_min": st.date_min,
            "date_max": st.date_max,
            "cost": round(rd.meta.total_cost, 2),
        },
        "summary": syn.one_line_summary if syn else "",
        "themes": [
            {
                "id": t.id,
                "name": t.name,
                "summary": t.summary,
                "wish": t.wish_summary,
                "count": t.count,
                "threads": t.unique_threads,
                "severity": t.severity_avg,
                "sentiment": t.sentiment,
                "category": t.primary_category,
                "products": t.top_products,
                "wtp": t.wtp_count,
                "switching": t.switching_count,
                "trend": t.trend,
                "quote": t.top_quotes[0].quote if t.top_quotes else "",
            }
            for t in themes
        ],
        "pains": [
            {
                "id": p.id,
                "t": tmap.get(p.id, ""),
                "pain": p.pain,
                "quote": p.quote,
                "cat": p.category,
                "prods": p.products_mentioned,
                "sev": p.severity,
                "ut": p.user_type,
                "comm": p.display_community,
                "link": p.permalink,
                "month": p.month,
                "wtp": p.willingness_to_pay_signal,
                "sw": p.switching_signal,
            }
            for p in rd.pains
            if p.verified and p.id in tmap
        ],
        "products": pnames,
        "product_stats": [p.model_dump() for p in products],
        "heat": heatmap(rd.pains, themes, pnames),
        "categories": category_counts(rd.pains),
        "findings": [f.model_dump() for f in syn.findings] if syn else [],
        "opportunities": [o.model_dump() for o in syn.opportunities] if syn else [],
        "product_notes": syn.product_notes if syn else {},
        "compare": rd.extra.get("compare"),
        "changes": rd.extra.get("diff"),
    }
    data.update(personal_data(rd))
    return data


def personal_data(rd: RunData) -> dict[str, Any]:
    """Goal-specific panels. Keys a goal does not use are null, which hides their tab."""
    pz = rd.extra.get("personalize") or {}
    ctx = pz.get("context") or (rd.meta.context.model_dump(mode="json") if rd.meta.context else {})
    goal = ctx.get("goal", "idea") if ctx else "idea"
    section = pz.get("section", {})
    return {
        "pz": {
            "goal": goal,
            "title": section.get("title", ""),
            "context": {
                k: ctx.get(k)
                for k in ("goal", "audience", "product_name", "competitors", "assumptions")
            }
            if ctx
            else {},
            "section": section,
            "action_plan": pz.get("action_plan", []),
            "audience_filter": pz.get("audience_filter", {}),
            "fallback": bool(pz.get("fallback")),
        }
        if pz
        else None,
        "opp_rows": rd.extra.get("opportunities") or [],
        "bank": rd.extra.get("language_bank") or [],
        "personas_full": pz.get("personas", []),
        "compete": {
            "competitors": pz.get("competitors", []),
            "switching": pz.get("switching", []),
            "positioning": section.get("positioning", []),
        }
        if goal == "compete" and pz
        else None,
        "improve": section.get("requests") if goal == "improve" else None,
        "marketing": {
            k: section.get(k, []) for k in ("headlines", "hooks", "objections", "post_ideas")
        }
        if goal == "marketing"
        else None,
    }


def render_dashboard(rd: RunData, path: Path | None = None) -> Path:
    out = path or rd.path / "dashboard.html"
    data = dashboard_data(rd)
    html = (
        env()
        .get_template("dashboard.html.j2")
        .render(
            title=f"Pain Miner · {rd.meta.topic}",
            data_json=safe_json(data),
            echarts_url=ECHARTS_URL,
        )
    )
    out.write_text(html, encoding="utf-8")
    return out
