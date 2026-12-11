import time

import pytest

from painminer.cache import Cache
from painminer.cost import BudgetExceededError, CostTracker, cost_of, estimate_run, price_for
from painminer.textutil import clean_source_text, slugify, split_sentences, truncate

from .conftest import make_item

MODELS = {
    "discover": "claude-sonnet-5-5",
    "filter": "claude-haiku-5-5",
    "extract": "claude-haiku-5-5",
    "cluster": "claude-sonnet-5-5",
    "synthesize": "claude-sonnet-5-5",
}


def test_slugify_and_truncate() -> None:
    assert slugify("Project Management Tools!") == "project-management-tools"
    assert slugify("???") == "run"
    assert truncate("abcdef", 4) == "abc…"
    assert truncate("abc", 4) == "abc"


def test_clean_source_text_unescapes() -> None:
    assert clean_source_text("a &amp; b &gt; c") == "a & b > c"


def test_split_sentences() -> None:
    assert split_sentences("One thing. Two things! Three?\nFour") == [
        "One thing.",
        "Two things!",
        "Three?",
        "Four",
    ]


def test_cost_of_known_and_unknown_models() -> None:
    assert cost_of("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert cost_of("claude-sonnet-5-5", 1_000_000, 0) == pytest.approx(2.0)
    assert cost_of("claude-sonnet-5-5", 0, 0, cache_read_tokens=1_000_000) == pytest.approx(0.2)
    assert cost_of("claude-sonnet-5-5", 0, 0, cache_write_tokens=1_000_000) == pytest.approx(2.5)
    assert cost_of("claude-haiku-5-5", 1_000_000, 0, batch=True) == pytest.approx(0.05)
    assert price_for("some-future-model") == (4.0, 20.0)


def test_tracker_records_and_enforces_budget() -> None:
    t = CostTracker(budget_usd=1.0)
    t.record("filter", "claude-sonnet-5-5", 100_000, 50_000)  # $0.20 + $0.50
    assert t.spent == pytest.approx(0.70)
    t.check(0.2)
    with pytest.raises(BudgetExceededError):
        t.check(0.5)
    t.record("filter", "claude-sonnet-5-5", 0, 0, cached=True)
    assert t.usage["filter"].cached_calls == 1
    assert t.usage["filter"].calls == 1


def test_estimate_scales_and_batch_discount() -> None:
    small = estimate_run(100, 12, 18, 24, MODELS)
    big = estimate_run(1000, 12, 18, 24, MODELS)
    assert big.cost > small.cost * 3
    assert big.comments == 12_000
    assert big.minutes > small.minutes
    batched = estimate_run(1000, 12, 18, 24, MODELS, batch=True)
    assert batched.cost_by_stage["extract"] == pytest.approx(big.cost_by_stage["extract"] / 2)
    assert batched.cost_by_stage["synthesize"] == big.cost_by_stage["synthesize"]
    # 1,000 threads should be a few dollars at most with the default models
    assert 0.2 < big.cost < 10


def test_cache_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = Cache(tmp_path / "c.db")
    it = make_item(1, "hello world")
    c.put_items([it])
    assert c.get_item(it.id) == it
    assert c.get_item("nope") is None
    c.put_search("k", [it.id])
    assert c.get_search("k") == [it.id]
    assert not c.thread_done("t", 60)
    c.mark_thread_done("t", 60)
    assert c.thread_done("t", 60)
    assert not c.thread_done("t", 100)  # asked for more comments than we fetched
    c.put_llm("key", "m", {"data": {"x": 1}})
    assert c.get_llm("key") == {"data": {"x": 1}}
    c.put_community("r", {"ok": True})
    assert c.get_community("r") == {"ok": True}
    assert c.stats()["items"] == 1
    c.close()


def test_cache_search_ttl(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    c = Cache(tmp_path / "c.db")
    c.put_search("k", ["a"])
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 8 * 86400)
    assert c.get_search("k") is None
