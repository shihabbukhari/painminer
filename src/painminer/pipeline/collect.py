"""Stage 2: search every source, rank candidate threads, fetch comment trees. Fully cached."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass, field

from painminer.cache import Cache
from painminer.models import DiscoveryPlan, Item
from painminer.sources.base import SearchSpec, Source

TIME_FILTERS = ("year", "all")
SORTS = ("relevance", "top")
SOURCE_WEIGHTS = {"reddit": 0.8, "hackernews": 0.2}
POOL_FACTOR = 3  # stop searching once we have 3x as many candidates as wanted threads


@dataclass
class CollectResult:
    posts: list[Item] = field(default_factory=list)
    comments: list[Item] = field(default_factory=list)
    searches_run: int = 0
    searches_cached: int = 0

    @property
    def items(self) -> list[Item]:
        return self.posts + self.comments


def build_specs(plan: DiscoveryPlan, source: Source, sitewide_limit: int = 100) -> list[SearchSpec]:
    """Site-wide searches first (broad), then per-community searches (focused)."""
    specs: list[SearchSpec] = []
    for t in TIME_FILTERS:
        for s in SORTS:
            for q in plan.queries:
                specs.append(SearchSpec(q, None, t, s, sitewide_limit))
    if source.has_communities:
        for t in TIME_FILTERS:
            for s in SORTS:
                # Query-major order, so a capped source still covers every community.
                for q in plan.queries:
                    for c in plan.communities:
                        specs.append(SearchSpec(q, c, t, s, 100))
    return specs


def rank_key(post: Item, hits: int) -> float:
    return hits * 2.0 + math.log1p(max(post.score, 0)) + math.log1p(post.num_comments)


def _strip(item: Item, keep_usernames: bool) -> Item:
    if keep_usernames or item.author is None:
        return item
    return item.model_copy(update={"author": None})


async def collect(
    plan: DiscoveryPlan,
    sources: list[Source],
    cache: Cache,
    target_threads: int,
    max_comments: int = 60,
    keep_usernames: bool = False,
    on_search: Callable[[int, int], None] | None = None,
    on_thread: Callable[[int, int], None] | None = None,
) -> CollectResult:
    result = CollectResult()
    weights = {s.name: SOURCE_WEIGHTS.get(s.name, 1.0) for s in sources}
    total_w = sum(weights.values()) or 1.0
    chosen: list[Item] = []

    for source in sources:
        quota = max(1, round(target_threads * weights[source.name] / total_w))
        pool: dict[str, tuple[Item, int]] = {}
        specs = build_specs(plan, source)
        for i, spec in enumerate(specs):
            if len(pool) >= quota * POOL_FACTOR:
                break
            key = f"{spec.key(source.name)}|v{source.search_version}"
            ids = cache.get_search(key)
            if ids is not None:
                posts = cache.get_items(ids)
                result.searches_cached += 1
            else:
                posts = [_strip(p, keep_usernames) for p in await source.search(spec)]
                cache.put_items(posts)
                cache.put_search(key, [p.id for p in posts])
                result.searches_run += 1
            for p in posts:
                prev = pool.get(p.id)
                pool[p.id] = (p, (prev[1] if prev else 0) + 1)
            if on_search:
                on_search(i + 1, len(specs))
        ranked = sorted(pool.values(), key=lambda ph: rank_key(*ph), reverse=True)
        chosen.extend(p for p, _ in ranked[:quota])

    seen: set[str] = set()
    posts = [p for p in chosen if not (p.id in seen or seen.add(p.id))]  # type: ignore[func-returns-value]
    result.posts = posts
    by_source = {s.name: s for s in sources}
    sem = asyncio.Semaphore(4)
    done = 0

    async def fetch(post: Item) -> list[Item]:
        nonlocal done
        async with sem:
            if cache.thread_done(post.thread_id, max_comments):
                cs = sorted(
                    cache.thread_items(post.thread_id), key=lambda c: c.score, reverse=True
                )[:max_comments]
            else:
                src = by_source[post.source]
                cs = [
                    _strip(c, keep_usernames) for c in await src.fetch_comments(post, max_comments)
                ]
                cache.put_items(cs)
                cache.mark_thread_done(post.thread_id, max_comments)
        done += 1
        if on_thread:
            on_thread(done, len(posts))
        return cs

    all_comments = await asyncio.gather(*(fetch(p) for p in posts))
    cseen: set[str] = set()
    for cs in all_comments:
        for c in cs:
            if c.id not in cseen:
                cseen.add(c.id)
                result.comments.append(c)
    return result
