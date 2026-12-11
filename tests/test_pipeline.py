from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from painminer.cost import CostTracker
from painminer.llm import LLMRequest, Usage
from painminer.llm_offline import OfflineLLM
from painminer.pipeline.runner import new_run_dir
from painminer.run_io import RunData, load_run

from .conftest import PRODUCTS, offline_opts, offline_runner


class CountingOffline(OfflineLLM):
    def __init__(self, tokens: int = 0, **kw: Any) -> None:
        super().__init__(products=PRODUCTS, **kw)
        self.calls = 0
        self.tokens = tokens

    async def call(self, req: LLMRequest) -> tuple[dict[str, Any], Usage]:
        self.calls += 1
        data, _ = await super().call(req)
        if "haiku" not in req.model:  # only the cheap stages are charged in this test
            return data, Usage()
        return data, Usage(input_tokens=self.tokens, output_tokens=self.tokens // 10)


def test_full_offline_run_writes_every_output(finished_run: RunData) -> None:
    d = finished_run.path
    for rel in (
        "report.md",
        "dashboard.html",
        "data/pains.json",
        "data/themes.json",
        "data/raw.jsonl",
        "data/pains.csv",
        "data/run_meta.json",
        "data/plan.json",
    ):
        assert (d / rel).exists(), rel
    meta = finished_run.meta
    assert all(meta.stages[s] == "done" for s in meta.stages)
    st = meta.stats
    assert st.threads > 50 and st.comments > st.threads
    assert st.pains_verified <= st.pains_extracted
    assert st.pains_dropped == st.pains_extracted - st.pains_verified > 0  # paraphrases caught
    assert 3 <= len(finished_run.themes) <= 25
    themed = sum(t.count for t in finished_run.themes)
    assert themed == sum(1 for p in finished_run.pains if p.verified)
    # every stored quote is verified and redacted of usernames
    assert all(p.verified for p in finished_run.pains)
    raw = [json.loads(line) for line in (d / "data/raw.jsonl").read_text().splitlines()]
    assert all(r.get("author") in (None, "u/[redacted]") for r in raw)
    with (d / "data/pains.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(finished_run.pains)
    assert "theme" in rows[0] and "quote" in rows[0]


async def test_resume_finished_run_makes_no_llm_calls(tmp_path: Path) -> None:
    out = tmp_path / "run"
    first = await offline_runner(out).run(offline_opts(40))
    llm = CountingOffline()
    again = await offline_runner(out, llm=llm).run(offline_opts(40))
    assert llm.calls == 0
    assert [t.name for t in again.themes] == [t.name for t in first.themes]


async def test_rerunning_a_stage_invalidates_downstream(tmp_path: Path) -> None:
    out = tmp_path / "run"
    await offline_runner(out).run(offline_opts(40))
    meta_path = out / "data" / "run_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["stages"]["extract"] = "pending"
    meta_path.write_text(json.dumps(meta))
    llm = CountingOffline()
    rd = await offline_runner(out, llm=llm).run(offline_opts(40))
    assert llm.calls > 0  # extract (and later stages) re-ran
    assert all(v == "done" for v in rd.meta.stages.values())


async def test_budget_stops_gracefully_with_partial_report(tmp_path: Path) -> None:
    out = tmp_path / "run"
    llm = CountingOffline(tokens=150_000)  # ~$0.02 per Haiku call
    runner = offline_runner(out, budget=0.10, llm=llm)
    rd = await runner.run(offline_opts(60))
    assert rd.meta.partial
    assert "budget" in rd.meta.partial_reason.lower()
    # the check runs before each call, so at most one call (~$0.02) overshoots
    assert runner.tracker.spent <= 0.10 + 0.03
    assert (out / "report.md").exists() and (out / "dashboard.html").exists()
    assert "partial" in (out / "report.md").read_text().lower()
    # resume with more budget completes the run
    llm2 = CountingOffline()
    tracker = CostTracker(100)
    llm2.tracker = tracker
    done = await offline_runner(out, budget=100, llm=llm2).run(offline_opts(60))
    assert not done.meta.partial
    assert load_run(out).meta.stats.pains_verified > 0


def test_new_run_dir_avoids_collisions(tmp_path: Path) -> None:
    from datetime import datetime

    day = datetime(2026, 12, 11)
    a = new_run_dir(tmp_path, "Project Management Tools!", day)
    assert a.name == "project-management-tools-2026-12-11"
    (a / "data").mkdir(parents=True)
    (a / "data" / "run_meta.json").write_text("{}")
    b = new_run_dir(tmp_path, "Project Management Tools!", day)
    assert b != a and b.name.startswith("project-management-tools-2026-12-11")
