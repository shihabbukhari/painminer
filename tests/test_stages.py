from __future__ import annotations

from typing import Any

import numpy as np

from painminer.cache import Cache
from painminer.cost import CostTracker
from painminer.embed import TfidfEmbedder
from painminer.llm import LLMClient, LLMRequest, Usage
from painminer.llm_offline import OfflineLLM
from painminer.models import DiscoveryPlan, Item
from painminer.pipeline.cluster import build_themes, cluster_vectors, target_themes
from painminer.pipeline.collect import collect
from painminer.pipeline.extract import extract_pains
from painminer.pipeline.filter import filter_items
from painminer.sources.base import Community, SearchSpec, Source

from .conftest import make_item


class ScriptedLLM(LLMClient):
    """Returns whatever the handler builds from the request; counts calls."""

    name = "scripted"
    use_cache = False

    def __init__(self, handler: Any, cost: float = 0.0) -> None:
        super().__init__(CostTracker(10))
        self.handler = handler
        self.calls = 0
        self.cost = cost

    async def call(self, req: LLMRequest) -> tuple[dict[str, Any], Usage]:
        self.calls += 1
        return self.handler(req), Usage(input_tokens=100, output_tokens=10)


class CountingSource(Source):
    name = "fixture"
    has_communities = True

    def __init__(self, posts: list[Item], comments: dict[str, list[Item]]) -> None:
        self.posts, self.comments = posts, comments
        self.searches = 0
        self.fetches = 0

    async def check_communities(self, names: list[str]) -> list[Community]:
        return [Community(n) for n in names]

    async def search(self, spec: SearchSpec) -> list[Item]:
        self.searches += 1
        return list(self.posts)

    async def fetch_comments(self, post: Item, limit: int) -> list[Item]:
        self.fetches += 1
        return self.comments.get(post.thread_id, [])[:limit]


def _posts_and_comments() -> tuple[list[Item], dict[str, list[Item]]]:
    posts = [
        make_item(
            i,
            f"post {i} body",
            kind="post",
            thread=f"fixture:t{i}",
            id=f"fixture:t{i}",
            author="alice",
        )
        for i in range(3)
    ]
    comments = {
        p.thread_id: [
            make_item(
                10 * j + k, f"comment {k}", thread=p.thread_id, id=f"fixture:c{j}{k}", author="bob"
            )
            for k in range(4)
        ]
        for j, p in enumerate(posts)
    }
    return posts, comments


async def test_collect_dedupes_strips_authors_and_uses_cache() -> None:
    posts, comments = _posts_and_comments()
    src = CountingSource(posts, comments)
    plan = DiscoveryPlan(topic="t", communities=["test"], queries=["q1", "q2"], products=[])
    cache = Cache(":memory:")
    res = await collect(plan, [src], cache, target_threads=3, max_comments=2)
    assert len(res.posts) == 3  # same posts returned by every search, counted once
    assert len(res.comments) == 6  # max_comments=2 per thread
    assert all(i.author is None for i in res.items)
    first_searches = src.searches
    res2 = await collect(plan, [src], cache, target_threads=3, max_comments=2)
    assert src.searches == first_searches  # served from the search cache
    assert src.fetches == 3  # thread comments came from cache the second time
    assert {i.id for i in res2.items} == {i.id for i in res.items}


async def test_collect_keeps_usernames_when_asked() -> None:
    posts, comments = _posts_and_comments()
    plan = DiscoveryPlan(topic="t", communities=[], queries=["q"], products=[])
    res = await collect(
        plan, [CountingSource(posts, comments)], Cache(":memory:"), 3, keep_usernames=True
    )
    assert {i.author for i in res.items} == {"alice", "bob"}


async def test_filter_maps_local_ids_and_keeps_failures() -> None:
    items = [make_item(i, f"text {i}") for i in range(5)]

    def handler(req: LLMRequest) -> dict[str, Any]:
        if "text 9" in req.user:  # second batch: model returns nothing usable
            return {"decisions": []}
        ds = [
            {"id": f"i{n}", "relevant": False, "relevance": 0.1, "reason": "off"}
            for n in range(1, 5)
        ]
        return {
            "decisions": [
                {"id": "i0", "relevant": True, "relevance": 1.7, "reason": "x"},
                *ds[:-1],
                {"id": "zzz", "relevant": True, "relevance": 1, "reason": "unknown id"},
            ]
        }

    items.extend(make_item(i, f"text {i}") for i in range(5, 10))
    res = await filter_items("topic", items, ScriptedLLM(handler), "m", batch_size=5)
    assert res.decisions["fixture:x0"].relevance == 1.0  # clamped
    assert not res.decisions["fixture:x1"].relevant
    assert res.decisions["fixture:x4"].reason == "not scored; kept"  # skipped -> kept
    assert set(res.relevant_ids()) == {"fixture:x0", "fixture:x4"}
    assert "zzz" not in res.decisions
    assert res.unprocessed == [f"fixture:x{i}" for i in range(5, 10)]


async def test_extract_drops_hallucinated_quotes_and_clamps() -> None:
    real = "Asana's timeline view is painfully slow with big projects."
    items = [make_item(1, f"Honestly. {real} Nothing else to add.")]

    def handler(req: LLMRequest) -> dict[str, Any]:
        base = {"pain": "slow timeline", "category": "performance", "severity": 9}
        return {
            "items": [
                {
                    "id": "i0",
                    "pains": [
                        {**base, "quote": real},
                        {**base, "quote": "Asana is the slowest tool ever made by humans."},
                        {**base, "quote": real + " extra", "category": "not-a-category"},
                    ],
                }
            ]
        }

    llm = ScriptedLLM(handler)
    res = await extract_pains("topic", items, llm, "m")
    assert [p.quote for p in res.pains] == [real]
    assert res.pains[0].severity == 5 and res.pains[0].verified
    assert res.report.total == 2 and res.report.verified == 1
    assert res.invalid_pains == 1
    assert res.dropped_examples[0]["quote"].startswith("Asana is the slowest")
    kept = await extract_pains("topic", items, llm, "m", keep_unverified=True)
    assert len(kept.pains) == 2 and not kept.pains[1].verified


def test_target_themes_bounds() -> None:
    assert target_themes(0) >= 0
    assert 8 <= target_themes(1500) <= 25
    assert target_themes(5) <= 5


def test_cluster_vectors_separates_blobs() -> None:
    rng = np.random.default_rng(0)
    centers = np.eye(4)
    x = np.vstack([c + rng.normal(0, 0.02, (30, 4)) for c in centers])
    labels = cluster_vectors(x, min_themes=2, max_themes=8)
    assert len(labels) == 120
    for b in range(4):
        block = labels[b * 30 : (b + 1) * 30]
        assert len(set(block.tolist())) == 1
    assert len(set(labels.tolist())) == 4


async def test_build_themes_offline_names_and_stats() -> None:
    from painminer.models import Pain

    texts = {
        "pricing": "The per seat pricing is far too expensive for small teams",
        "mobile": "The mobile app crashes constantly when I open a board",
    }
    pains = []
    for i in range(40):
        key = "pricing" if i % 2 else "mobile"
        q = f"{texts[key]} number {i}"
        pains.append(
            Pain(
                pain=texts[key],
                quote=q,
                category="pricing" if key == "pricing" else "reliability",
                severity=3 + i % 3,
                id=f"p{i}",
                item_id=f"x{i}",
                thread_id=f"t{i % 7}",
                source="fixture",
                community="test",
                permalink="https://example.com",
                created_utc=1_760_000_000,
                item_score=1,
                relevance=1.0,
                verified=True,
            )
        )
    themes = await build_themes("pm", pains, TfidfEmbedder(), OfflineLLM(CostTracker(1)), "m")
    assert sum(t.count for t in themes) == 40
    assert all(t.name and t.top_quotes for t in themes)
    assert themes == sorted(themes, key=lambda t: t.score, reverse=True)
    assert [t.id for t in themes] == [f"t{i + 1}" for i in range(len(themes))]


def test_offline_headline_reads_naturally() -> None:
    from painminer.llm_offline import headline

    prods = {"Notion", "ClickUp", "Jira"}
    assert headline("Search in Notion is so slow that we stopped using it.", prods) == (
        "Search in the tool is so slow"
    )
    assert headline("Every update makes ClickUp slower.", prods) == "Every update makes it slower"
    assert headline("Our Jira setup has 40 custom fields", prods).startswith("Setup has")
    assert headline("Jira.", prods) == ""
