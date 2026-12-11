"""Skill mode: collect writes batches, Claude writes JSONL, build verifies and renders."""

from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from painminer.cli import app
from painminer.llm_host import HostLLM, load_host_extractions

from .conftest import FIXTURES

runner = CliRunner()


def _first_item(batch: Path) -> tuple[str, str]:
    text = batch.read_text(encoding="utf-8")
    m = re.search(r"### item_id: (\S+)  \[[^\]]+\]\n(.+?)(?=\n\n### |\Z)", text, re.S)
    assert m
    return m.group(1), m.group(2).strip()


def test_collect_then_build_verifies_claude_quotes(tmp_path: Path) -> None:
    out = tmp_path / "run"
    res = runner.invoke(
        app,
        [
            "collect",
            "project management tools",
            "--out",
            str(out),
            "--threads",
            "8",
            "--fixtures",
            str(FIXTURES),
            "--goal",
            "idea",
        ],
    )
    assert res.exit_code == 0, res.output
    batches = sorted((out / "claude").glob("batch-*.md"))
    assert batches and (out / "claude" / "INSTRUCTIONS.md").exists()
    item_id, body = _first_item(batches[0])
    real = body.splitlines()[-1].strip()
    lines = [
        {
            "item_id": item_id,
            "pains": [
                {
                    "pain": "Real.",
                    "quote": real,
                    "category": "other",
                    "products_mentioned": [],
                    "severity": 3,
                    "wish": None,
                    "willingness_to_pay_signal": False,
                    "switching_signal": False,
                    "user_type": "unknown",
                },
                {
                    "pain": "Made up.",
                    "quote": "This sentence is not in the thread at all.",
                    "category": "other",
                    "products_mentioned": [],
                    "severity": 3,
                    "wish": None,
                    "willingness_to_pay_signal": False,
                    "switching_signal": False,
                    "user_type": "unknown",
                },
            ],
            "praise": [],
            "switches": [],
        },
    ]
    (out / "claude" / "pains.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")

    status = runner.invoke(app, ["build", str(out), "--status"])
    assert "answered 1 of" in status.output

    res = runner.invoke(app, ["build", str(out)])
    assert res.exit_code == 0, res.output
    assert (out / "dashboard.html").exists() and (out / "report.md").exists()
    pains = json.loads((out / "data" / "pains.json").read_text())
    assert any(p["item_id"] == item_id and p["quote"] == real for p in pains)
    dropped = json.loads((out / "data" / "dropped_quotes.json").read_text())
    assert {"item_id": item_id, "quote": "This sentence is not in the thread at all."} in dropped
    meta = json.loads((out / "data" / "run_meta.json").read_text())
    assert meta["params"]["llm"] == "host"
    assert meta["params"]["host_extraction"]["items_by_claude"] == 1
    assert meta["total_cost"] == 0 if "total_cost" in meta else True


def test_load_host_extractions_reports_bad_lines(tmp_path: Path) -> None:
    d = tmp_path / "claude"
    d.mkdir()
    (d / "pains.jsonl").write_text('{"item_id": "a", "pains": []}\nnot json\n{"pains": []}\n')
    (d / "pains-2.jsonl").write_text('{"item_id": "a", "pains": [{"quote": "x"}]}\n')
    ext, problems = load_host_extractions(tmp_path)
    assert list(ext) == ["a"] and len(ext["a"]["pains"]) == 1
    assert len(problems) == 2


async def test_host_llm_falls_back_per_item() -> None:
    llm = HostLLM({"x1": {"item_id": "x1", "pains": [{"quote": "q"}]}})
    data = llm._task_extract(
        {
            "items": [
                {"id": "i0", "item_id": "x1", "text": "anything"},
                {
                    "id": "i1",
                    "item_id": "x2",
                    "text": "ClickUp is so slow it takes ten seconds to load.",
                },
            ]
        }
    )
    assert data["items"][0]["pains"] == [{"quote": "q"}]
    assert llm.covered == 1 and llm.fallback == 1


def test_host_llm_uses_claude_theme_names_only_for_matching_clusters(tmp_path: Path) -> None:
    from painminer.llm_host import cluster_signature

    clusters = [
        {"id": 0, "pains": ["Jira is slow"], "size": 1, "products": []},
        {"id": 1, "pains": ["Seats cost too much"], "size": 1, "products": []},
    ]
    llm = HostLLM({}, run_dir=tmp_path)
    default = llm._task_name_themes({"topic": "pm", "clusters": clusters})
    assert (tmp_path / "claude" / "THEMES.md").exists() and not llm.themes_named_by_claude
    names = {
        "signature": cluster_signature(clusters),
        "themes": [
            {
                "cluster_ids": [0],
                "name": "Slow tools",
                "summary": "s",
                "wish_summary": "w",
                "sentiment": "angry",
            }
        ],
    }
    (tmp_path / "claude" / "themes.json").write_text(json.dumps(names))
    named = llm._task_name_themes({"topic": "pm", "clusters": clusters})["themes"]
    assert named[0]["name"] == "Slow tools"
    assert named[1]["name"] == default["themes"][1]["name"]
    names["signature"] = "stale"
    (tmp_path / "claude" / "themes.json").write_text(json.dumps(names))
    assert llm._task_name_themes({"topic": "pm", "clusters": clusters}) == default
