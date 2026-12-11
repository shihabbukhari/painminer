from __future__ import annotations

import asyncio
from importlib import resources
from pathlib import Path

import pytest

from painminer.cache import Cache
from painminer.config import Config
from painminer.cost import CostTracker
from painminer.embed import TfidfEmbedder
from painminer.llm_offline import OfflineLLM
from painminer.models import Item
from painminer.pipeline.runner import Runner, RunOptions
from painminer.run_io import RunData
from painminer.sources.fixtures import FixtureSource

PRODUCTS = ["ClickUp", "Asana", "Notion", "Jira", "Monday.com", "Trello", "Basecamp", "Linear"]
FIXTURES = Path(str(resources.files("painminer") / "data" / "fixtures" / "pm_tools.jsonl"))


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAINMINER_HOME", str(tmp_path / "home"))
    for var in ("ANTHROPIC_API_KEY", "REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET"):
        monkeypatch.delenv(var, raising=False)


def make_item(
    i: int, text: str, kind: str = "comment", thread: str = "fixture:p1", **kw: object
) -> Item:
    base: dict[str, object] = {
        "id": f"fixture:x{i}",
        "source": "fixture",
        "kind": kind,
        "thread_id": thread,
        "community": "test",
        "title": "Thread title",
        "body": text,
        "score": i,
        "created_utc": 1_760_000_000 + i * 86_400,
        "permalink": f"https://example.com/x{i}",
    }
    base.update(kw)
    return Item.model_validate(base)


def offline_runner(out: Path, budget: float = 10.0, llm: OfflineLLM | None = None) -> Runner:
    tracker = CostTracker(budget)
    llm = llm or OfflineLLM(tracker, products=PRODUCTS, simulate_paraphrase=True)
    llm.tracker = tracker
    return Runner(
        out, Config(), llm, [FixtureSource(FIXTURES)], Cache(":memory:"), tracker, TfidfEmbedder()
    )


def offline_opts(threads: int = 80) -> RunOptions:
    return RunOptions(
        topic="project management tools", threads=threads, products=PRODUCTS, synthetic=True
    )


@pytest.fixture(scope="session")
def finished_run(tmp_path_factory: pytest.TempPathFactory) -> RunData:
    out = tmp_path_factory.mktemp("run") / "pm-run"
    return asyncio.run(offline_runner(out).run(offline_opts(120)))
