"""`painminer ideas`: product ideas ranked by evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from painminer import schemas
from painminer.commands._common import theme_brief
from painminer.llm import LLMClient, LLMRequest
from painminer.prompts import load_prompt
from painminer.run_io import RunData, write_json


async def ideas(rd: RunData, llm: LLMClient, model: str) -> tuple[list[dict[str, Any]], Path]:
    brief = theme_brief(rd)
    opps = [o.model_dump() for o in rd.synthesis.opportunities] if rd.synthesis else []
    import json

    req = LLMRequest(
        stage="ask",
        task="ideas",
        model=model,
        system=load_prompt("ideas").text,
        user=(
            f"Topic: {rd.meta.topic}\n\nThemes:\n{json.dumps(brief, indent=1)}\n\n"
            f"Opportunities:\n{json.dumps(opps, indent=1)}"
        ),
        schema=schemas.IDEAS,
        max_tokens=6_000,
        effort="medium",
        expected_output_tokens=2_500,
        payload={"themes": brief, "opportunities": opps},
    )
    res = await llm.run_one(req)
    if not res.ok or res.data is None:
        raise RuntimeError(f"Could not generate ideas: {res.error}")
    by_id = {t.id: t for t in rd.themes}
    out = []
    for idea in res.data.get("ideas", []):
        ts = [by_id[i] for i in idea.get("theme_ids", []) if i in by_id]
        pains = sum(t.count for t in ts)
        sev = sum(t.severity_avg * t.count for t in ts) / pains if pains else 0.0
        signals = sum(t.wtp_count + t.switching_count for t in ts)
        quotes = [q.model_dump() for t in ts for q in t.top_quotes[:2]][:4]
        out.append(
            {
                **idea,
                "evidence_pains": pains,
                "evidence_threads": sum(t.unique_threads for t in ts),
                "signals": signals,
                "severity_avg": round(sev, 2),
                "score": round(pains * sev * (1 + signals / max(1, pains)), 1),
                "quotes": quotes,
                "themes": [t.name for t in ts],
            }
        )
    out.sort(key=lambda i: i["score"], reverse=True)
    write_json(rd.data / "ideas.json", out)
    path = rd.path / "ideas.md"
    path.write_text(render_md(rd, out), encoding="utf-8")
    return out, path


def render_md(rd: RunData, ideas: list[dict[str, Any]]) -> str:
    lines = [
        f"# Product ideas: {rd.meta.topic}",
        "",
        "*Ranked by evidence: mentions × severity, boosted by willingness-to-pay and "
        "switching signals. Ideas are interpretation; the counts and quotes are data.*",
        "",
    ]
    for n, i in enumerate(ideas, 1):
        lines += [
            f"## {n}. {i['title']}",
            "",
            f"**Who it's for:** {i['who_its_for']}",
            "",
            f"**The pain:** {i['the_pain']}",
            "",
            f"**The proof:** {i['evidence_pains']} pains in {i['evidence_threads']} threads, "
            f"average severity {i['severity_avg']:.1f}/5, {i['signals']} pay/switch signals "
            f"({', '.join(i['themes'])}).",
            "",
        ]
        lines += [
            f'> "{q["quote"]}" · {q["community"]} · [source]({q["permalink"]})\n'
            for q in i["quotes"]
        ]
        lines += ["**What to build first:**", ""] + [f"- {s}" for s in i["what_to_build_first"]]
        lines += ["", f"**Biggest risk:** {i['risks']}", ""]
    return "\n".join(lines)
