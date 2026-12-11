"""`painminer export`: hand a run to other tools (Notion, spreadsheets, JSON pipelines)."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from painminer.run_io import RunData, pain_rows

FORMATS = ("notion", "csv", "json")


def export_run(rd: RunData, fmt: str, out: Path | None = None) -> Path:
    if fmt not in FORMATS:
        raise ValueError(f"Unknown format {fmt!r}; choose one of {', '.join(FORMATS)}")
    target = out or rd.path / f"export-{fmt}"
    target.mkdir(parents=True, exist_ok=True)
    names = {pid: t.name for t in rd.themes for pid in t.pain_ids}
    rows = pain_rows([p for p in rd.pains if p.verified], names)

    if fmt == "json":
        bundle = {
            "meta": rd.meta.model_dump(mode="json"),
            "plan": rd.plan.model_dump(mode="json") if rd.plan else None,
            "themes": [t.model_dump(mode="json") for t in rd.themes],
            "synthesis": rd.synthesis.model_dump(mode="json") if rd.synthesis else None,
            "pains": rows,
        }
        path = target / "painminer.json"
        path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    _write_csv(target / "pains.csv", rows)
    theme_rows = [
        {
            "id": t.id,
            "name": t.name,
            "summary": t.summary,
            "mentions": t.count,
            "threads": t.unique_threads,
            "severity_avg": t.severity_avg,
            "products": "; ".join(p for p, _ in t.top_products),
            "wish": t.wish_summary,
            "willingness_to_pay": t.wtp_count,
            "switching": t.switching_count,
            "top_quote": t.top_quotes[0].quote if t.top_quotes else "",
        }
        for t in rd.themes
    ]
    _write_csv(target / "themes.csv", theme_rows)
    if fmt == "notion":
        # Notion's importer turns a Markdown file into a page and a CSV into a database.
        page = target / f"Pain Miner - {rd.meta.topic}.md"
        report = rd.path / "report.md"
        if report.exists():
            shutil.copyfile(report, page)
        (target / "README.txt").write_text(
            "Import into Notion: Settings > Import > Markdown & CSV.\n"
            "- The .md file becomes the report page.\n"
            "- pains.csv and themes.csv become databases you can filter and sort.\n",
            encoding="utf-8",
        )
    return target


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        if not rows:
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
