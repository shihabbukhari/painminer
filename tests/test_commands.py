from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from painminer.commands.ask import ask
from painminer.commands.compare import compare, compare_queries, compare_stats
from painminer.commands.export import export_run
from painminer.commands.ideas import ideas
from painminer.commands.personas import personas, user_type_groups
from painminer.commands.watch import diff_runs, parse_interval, write_diff
from painminer.llm_offline import OfflineLLM
from painminer.run_io import RunData, load_run

from .conftest import PRODUCTS


@pytest.fixture
def run_copy(finished_run: RunData, tmp_path: Path) -> RunData:
    dst = tmp_path / finished_run.path.name
    shutil.copytree(finished_run.path, dst)
    return load_run(dst)


async def test_ask_cites_verified_quotes(run_copy: RunData) -> None:
    ans = await ask(run_copy, "What do people say about pricing?", OfflineLLM(), "m")
    assert ans.answer
    quotes = {p.quote for p in run_copy.pains}
    assert ans.citations and all(c["quote"] in quotes for c in ans.citations)
    log = (run_copy.data / "asks.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["question"].startswith("What do people say")


async def test_personas_and_ideas_write_files(run_copy: RunData) -> None:
    groups = user_type_groups(run_copy)
    assert groups and all(g["count"] > 0 for g in groups)
    result, path = await personas(run_copy, OfflineLLM(), "m")
    assert 1 <= len(result) <= 6 and path.exists()
    assert (run_copy.data / "personas.json").exists()
    items, ipath = await ideas(run_copy, OfflineLLM(), "m")
    assert items and ipath.exists()
    assert all(i["evidence_pains"] > 0 and i["quotes"] for i in items)
    assert items == sorted(items, key=lambda i: i["score"], reverse=True)


async def test_compare_stats_and_output(run_copy: RunData) -> None:
    assert any("ClickUp" in q for q in compare_queries(["ClickUp", "Asana"]))
    stats = compare_stats(run_copy, ["ClickUp", "Asana"])
    assert [s["name"] for s in stats] == ["ClickUp", "Asana"]
    assert all(s["mentions"] >= 0 for s in stats)
    data, path = await compare(run_copy, ["ClickUp", "Asana"], OfflineLLM(), "m")
    assert path.exists() and (run_copy.data / "compare.json").exists()
    assert data["products"]


@pytest.mark.parametrize("fmt", ["csv", "json", "notion"])
def test_export_formats(run_copy: RunData, fmt: str) -> None:
    out = export_run(run_copy, fmt)
    files = [out] if out.is_file() else list(out.iterdir())
    assert files
    if fmt == "csv":
        with next(f for f in files if f.suffix == ".csv").open() as fh:
            assert next(csv.DictReader(fh))["quote"]
    if fmt == "json":
        bundle = json.loads(next(f for f in files if f.suffix == ".json").read_text())
        assert bundle["themes"] and bundle["pains"]
    if fmt == "notion":
        assert any(f.suffix in {".md", ".csv"} for f in files)


def test_export_rejects_unknown_format(run_copy: RunData) -> None:
    with pytest.raises(ValueError, match="Unknown format"):
        export_run(run_copy, "xml")


def test_parse_interval() -> None:
    assert parse_interval("30m") == 1800
    assert parse_interval("7d") == 7 * 86400
    assert parse_interval("2w") == 14 * 86400
    with pytest.raises(ValueError, match="Invalid interval"):
        parse_interval("soon")


def test_diff_runs_detects_new_and_gone(run_copy: RunData, finished_run: RunData) -> None:
    prev = load_run(finished_run.path)
    prev.themes = prev.themes[1:]  # pretend the top theme did not exist last time
    cur = run_copy
    cur.themes = cur.themes[:-1]  # and the last one has gone
    diff = diff_runs(cur, prev)
    statuses = {r["theme"]: r["status"] for r in diff["themes"]}
    assert statuses[cur.themes[0].name] == "new"
    assert statuses[finished_run.themes[-1].name] == "gone"
    path = write_diff(cur, diff)
    assert "What changed" in path.read_text()


def test_products_used_in_fixture_run(finished_run: RunData) -> None:
    mentioned = {p for pain in finished_run.pains for p in pain.products_mentioned}
    assert mentioned & set(PRODUCTS)
