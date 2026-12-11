from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from painminer.llm_offline import OfflineLLM
from painminer.models import Mention, RunContext
from painminer.pipeline.personalize import (
    feature_fit,
    language_bank,
    opportunities,
    personalize,
    switch_flows,
)
from painminer.render.report import render_report
from painminer.run_io import RunData, load_run

GOALS = ["idea", "improve", "compete", "marketing"]


def ctx_for(goal: str) -> RunContext:
    return RunContext(
        goal=goal,
        audience="small agencies",
        audience_types=["agency"],
        competitors=["ClickUp", "Asana"],
        product_name="Flowdesk",
        product_summary="A client portal for agencies.",
        product_features=["client portal", "time tracking", "Gantt charts"],
    )


@pytest.fixture
def run_copy(finished_run: RunData, tmp_path: Path) -> RunData:
    dst = tmp_path / finished_run.path.name
    shutil.copytree(finished_run.path, dst)
    return load_run(dst)


def test_run_writes_personalization_files(finished_run: RunData) -> None:
    d = finished_run.data
    for name in ("personalize", "opportunities", "language_bank", "personas"):
        assert (d / f"{name}.json").exists(), name
    assert finished_run.meta.stages["personalize"] == "done"
    assert "## For your goal:" in (finished_run.path / "report.md").read_text()


def test_language_bank_phrases_are_verbatim(finished_run: RunData) -> None:
    quotes = [p.quote for p in finished_run.pains if p.verified]
    bank = language_bank(finished_run.themes, finished_run.pains)
    phrases = [ph for b in bank for ph in b["phrases"]]
    assert phrases
    for ph in phrases:
        assert ph["count"] >= 2
        assert any(ph["phrase"] in q for q in quotes), ph["phrase"]
        assert not any(c in ph["phrase"] for c in ",;:!?")


def test_opportunity_rows_carry_counts_and_estimates(finished_run: RunData) -> None:
    praise = [m for m in finished_run.mentions if m.kind == "praise"]
    assert praise, "fixtures include praise"
    rows = opportunities(finished_run.themes, finished_run.pains, praise, ctx_for("idea"))
    assert len(rows) == len(finished_run.themes)
    by_theme = {t.id: t.count for t in finished_run.themes}
    for r in rows:
        assert r["frequency"] == by_theme[r["theme_id"]]
        assert 0.0 <= r["praise_ratio"] <= 1.0
        assert r["solve_is_estimate"] is True
        assert r["audience_pains"] <= r["frequency"]
    assert any(r["praise"] > 0 for r in rows)


async def test_audience_weighting_changes_rank(finished_run: RunData) -> None:
    llm = OfflineLLM()
    plain = await personalize(
        "t",
        RunContext(goal="idea"),
        finished_run.themes,
        finished_run.pains,
        finished_run.mentions,
        llm,
        "m",
    )
    weighted = await personalize(
        "t",
        RunContext(goal="idea", audience="developers", audience_types=["developer"]),
        finished_run.themes,
        finished_run.pains,
        finished_run.mentions,
        llm,
        "m",
    )
    top = {r["theme_id"]: r["weighted_frequency"] for r in weighted["opportunities"]}
    base = {r["theme_id"]: r["weighted_frequency"] for r in plain["opportunities"]}
    assert any(top[k] > base[k] for k in top)
    assert weighted["audience_filter"]["types"] == ["developer"]


@pytest.mark.parametrize("goal", GOALS)
async def test_every_goal_produces_its_section(finished_run: RunData, goal: str) -> None:
    out = await personalize(
        "project management tools",
        ctx_for(goal),
        finished_run.themes,
        finished_run.pains,
        finished_run.mentions,
        OfflineLLM(),
        "m",
    )
    sec = out["section"]
    assert sec["goal"] == goal
    assert 2 <= len(out["personas"]) <= 4
    assert len(out["action_plan"]) == 3
    for step in out["action_plan"]:
        assert step["proof"]["mentions"] > 0 and step["proof"]["quote"]["quote"]
    valid_quotes = {p.quote for p in finished_run.pains}
    if goal == "idea":
        assert len(sec["opportunities"]) == 5
        assert all(o["build_first"] for o in sec["opportunities"])
    elif goal == "improve":
        assert {r["fit"] for r in sec["requests"]} <= {"solved", "partly", "gap"}
        assert sec["has_product_info"]
    elif goal == "compete":
        assert [c["name"] for c in sec["competitors"]] == ["ClickUp", "Asana"]
        assert sec["positioning"]
        for c in sec["competitors"]:
            assert all(q["quote"] in valid_quotes for q in c["quotes"])
    else:
        assert len(sec["post_ideas"]) == 20
        assert sec["hooks"] and sec["headlines"]


def test_switch_flows_use_same_post_reason() -> None:
    from painminer.models import Pain, Theme

    pain = Pain(
        pain="Too slow",
        quote="It is far too slow.",
        severity=4,
        id="p1",
        item_id="i1",
        thread_id="t",
        source="fixture",
        community="c",
        permalink="x",
        created_utc=0,
        verified=True,
    )
    theme = Theme(id="t1", name="Slowness", summary="", pain_ids=["p1"], count=1)
    m = Mention(
        kind="switch",
        quote="We switched from A to B.",
        product="A",
        to_product="B",
        status="switched",
        item_id="i1",
        thread_id="t",
        source="fixture",
        community="c",
        permalink="x",
        created_utc=0,
    )
    lone = m.model_copy(update={"item_id": "i2", "to_product": ""})
    flows = switch_flows([theme], [pain], [m, lone])
    assert {"from": "A", "reason": "Slowness", "to": "B", "status": "switched", "count": 1} in flows
    assert any(
        f["reason"] == "Reason not stated" and f["to"] == "Unnamed alternative" for f in flows
    )


def test_feature_fit_fallback() -> None:
    from painminer.models import Theme

    t = Theme(id="t1", name="No client portal", summary="clients need a portal to see progress")
    assert feature_fit(["client portal"], "", t)[0] == "solved"
    assert feature_fit([], "", t)[0] == "gap"


@pytest.mark.parametrize("goal", GOALS)
async def test_report_goal_section_renders(run_copy: RunData, goal: str, tmp_path: Path) -> None:
    out = await personalize(
        run_copy.meta.topic,
        ctx_for(goal),
        run_copy.themes,
        run_copy.pains,
        run_copy.mentions,
        OfflineLLM(),
        "m",
    )
    out.pop("opportunities")
    out.pop("language_bank")
    run_copy.extra["personalize"] = json.loads(json.dumps(out))
    text = render_report(run_copy, tmp_path / "r.md").read_text()
    head = text.split("## 1. One-line summary")[0]
    assert "### Action plan" in head and "### Who is complaining" in head
    marker = {
        "idea": "### Top 5 opportunities",
        "improve": "### What to fix or add",
        "compete": "### Competitor weak spots",
        "marketing": "### 20 post and ad ideas",
    }
    assert marker[goal] in head
    assert ".- **" not in head  # list items never run together
