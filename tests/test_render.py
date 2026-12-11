from __future__ import annotations

import json
import re
from pathlib import Path

from painminer.render.dashboard import dashboard_data, render_dashboard, safe_json
from painminer.render.report import render_report
from painminer.run_io import RunData, load_run


def test_report_has_all_sections(finished_run: RunData) -> None:
    text = (finished_run.path / "report.md").read_text()
    for n, title in enumerate(
        [
            "One-line summary",
            "Top findings",
            "Themes at a glance",
            "Themes in detail",
            "Opportunities",
            "Product leaderboard",
            "Willingness to pay and switching",
            "Limits of this research",
            "Appendix: threads used",
        ],
        start=1,
    ):
        assert f"## {n}. {title}" in text
    assert "synthetic" in text.lower()  # fixture data is labeled
    assert "interpretation" in text.lower()  # opportunities are labeled as such
    assert "verified" in text.lower()
    for t in finished_run.themes[:3]:
        assert t.name in text


def test_report_quotes_are_verbatim(finished_run: RunData) -> None:
    text = (finished_run.path / "report.md").read_text()
    quotes = {p.quote for p in finished_run.pains}
    shown = re.findall(r'^> "(.+?)"', text, flags=re.M)
    assert shown
    normalized = {q.replace("\\", "") for q in shown}
    assert any(q in quotes for q in normalized)


def test_safe_json_cannot_break_out_of_script() -> None:
    s = safe_json({"q": "</script><script>alert(1)</script> & <!--"})
    assert "</script" not in s and "<!--" not in s
    assert json.loads(s)["q"].startswith("</script>")


def test_dashboard_is_self_contained_and_escaped(finished_run: RunData, tmp_path: Path) -> None:
    rd = load_run(finished_run.path)
    evil = rd.pains[0].model_copy(update={"quote": "</script><img src=x onerror=alert(1)>"})
    rd.pains[0] = evil
    out = render_dashboard(rd, tmp_path / "d.html")
    html = out.read_text()
    assert html.count("</script>") == html.count("<script")  # nothing extra closed a tag
    assert "onerror=alert(1)>" not in html
    assert "cdn.jsdelivr.net/npm/echarts" in html
    assert "textContent" in html
    data = dashboard_data(rd)
    assert data["kpis"] and data["themes"] and data["pains"]
    assert {"t", "quote", "sev", "link"} <= set(data["pains"][0])


def test_report_renders_without_synthesis(finished_run: RunData, tmp_path: Path) -> None:
    rd = load_run(finished_run.path)
    rd.synthesis = None
    path = render_report(rd, tmp_path / "r.md")
    assert "## 3. Themes at a glance" in path.read_text()


def test_dashboard_personal_panels_follow_goal(finished_run, tmp_path) -> None:  # type: ignore[no-untyped-def]
    import asyncio
    import json as _json
    import shutil

    from painminer.llm_offline import OfflineLLM
    from painminer.models import RunContext
    from painminer.pipeline.personalize import personalize
    from painminer.render.dashboard import dashboard_data, render_dashboard
    from painminer.run_io import load_run

    for goal in ("idea", "improve", "compete", "marketing"):
        dst = tmp_path / goal
        shutil.copytree(finished_run.path, dst)
        rd = load_run(dst)
        ctx = RunContext(goal=goal, competitors=["ClickUp"], product_summary="client portal")
        out = asyncio.run(
            personalize("t", ctx, rd.themes, rd.pains, rd.mentions, OfflineLLM(), "m")
        )
        rd.extra["opportunities"] = out.pop("opportunities")
        rd.extra["language_bank"] = out.pop("language_bank")
        rd.extra["personalize"] = _json.loads(_json.dumps(out))
        d = dashboard_data(rd)
        assert d["pz"]["goal"] == goal
        assert (d["compete"] is not None) == (goal == "compete")
        assert (d["improve"] is not None) == (goal == "improve")
        assert (d["marketing"] is not None) == (goal == "marketing")
        assert d["opp_rows"] and d["personas_full"]
        # The synthesis cards keep their own key and shape.
        assert all("theme_ids" in o for o in d["opportunities"])
        html = render_dashboard(rd).read_text()
        assert (
            'id="tab-language"' in html
            and "</script>" not in html.split('id="pm-data">')[1].split("</script>")[0]
        )
