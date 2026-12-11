"""`painminer personas`: 2 to 4 evidence-based personas, shared with the personalize stage.

Every run already writes ``data/personas.json`` during personalization. This command re-runs
that step on a finished run (for example after changing the audience) and writes a readable
``personas.md``. Counts, themes and quotes come from the data; the model only names each group
and describes its goals from theme summaries.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from painminer.llm import LLMClient
from painminer.pipeline.personalize import persona_groups, personalize
from painminer.run_io import RunData, write_json

__all__ = ["persona_groups", "personas", "render_md"]


async def personas(rd: RunData, llm: LLMClient, model: str) -> tuple[list[dict[str, Any]], Path]:
    out = await personalize(
        rd.meta.topic, rd.meta.context, rd.themes, rd.pains, rd.mentions, llm, model
    )
    result: list[dict[str, Any]] = out["personas"]
    write_json(rd.data / "personas.json", result)
    path = rd.path / "personas.md"
    path.write_text(render_md(rd, result), encoding="utf-8")
    return result, path


def render_md(rd: RunData, result: list[dict[str, Any]]) -> str:
    lines = [
        f"# Personas: {rd.meta.topic}",
        "",
        "| Persona | User type | Pains | Share | Willingness to pay | Switching |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p in result:
        lines.append(
            f"| {p['name']} | {p['user_type']} | {p['count']} | {p['share']:.0%} | "
            f"{p['wtp']} | {p['switching']} |"
        )
    lines += [
        "",
        "*User types are model estimates from what each author wrote. Names and goals "
        "are interpretation; counts and quotes are data.*",
        "",
    ]
    for p in result:
        lines += [f"## {p['name']}", "", f"*{p['user_type']} · {p['count']} verified pains*", ""]
        if p.get("description"):
            lines += [p["description"], ""]
        if p.get("goals"):
            lines += ["**Goals**", ""] + [f"- {g}" for g in p["goals"]] + [""]
        lines += ["**Top themes**", ""]
        lines += [f"- {t['name']} ({t['count']})" for t in p["top_themes"]]
        lines += ["", "**In their words**", ""]
        lines += [f'> "{q["quote"]}" · [source]({q["link"]})\n' for q in p["quotes"]]
        lines.append("")
    return "\n".join(lines)
