"""Reddit without an account: the PullPush public archive (api.pullpush.io).

Reddit's own API refuses anonymous requests, so with no Reddit app credentials Pain Miner reads
the PullPush archive instead. Nothing touches the user's Reddit account. Trade-offs:

* the archive trails Reddit by weeks to months, so ``newest`` is reported to the user;
* comment counts and scores are captured when a post is archived, so they are not trusted for
  ranking: threads are ranked by how many searches hit them and must name the topic;
* site-wide search is noisy, so only searches inside chosen subreddits are run;
* it is a free community service: one request per second, a few dozen per run, and any failure
  skips Reddit instead of stopping the run.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from painminer import __version__
from painminer.models import Item
from painminer.sources.base import Community, SearchSpec, Source
from painminer.sources.hackernews import hn_query, mentions_all
from painminer.textutil import clean_source_text

API = "https://api.pullpush.io/reddit"
GONE = ("[deleted]", "[removed]", "")
STALE_DAYS = 365
MAX_SEARCHES = 40  # per run: this is a free community service


class RedditArchiveSource(Source):
    name = "reddit"
    has_communities = True
    search_version = "archive1"

    def __init__(self, client: httpx.AsyncClient | None = None, min_interval: float = 1.0) -> None:
        self.http = client or httpx.AsyncClient(
            timeout=40.0,
            headers={"User-Agent": f"painminer/{__version__} (open-source research tool)"},
        )
        self.min_interval = min_interval
        self._lock = asyncio.Lock()
        self._last = 0.0
        self.failures = 0
        self.searches = 0
        self.newest = 0.0  # created_utc of the newest item seen, to report how fresh the data is

    async def aclose(self) -> None:
        await self.http.aclose()

    async def _get(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]] | None:
        for attempt in range(4):
            async with self._lock:
                wait = self._last + self.min_interval - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                self._last = time.monotonic()
            try:
                resp = await self.http.get(f"{API}{path}", params=params)
            except httpx.TransportError:
                await asyncio.sleep(2 * 2**attempt * self.min_interval)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                await asyncio.sleep(2 * 2**attempt * self.min_interval)
                continue
            if resp.status_code != 200:
                break
            try:
                body = resp.json()
            except ValueError:
                break
            if body.get("error") or body.get("data") is None:
                await asyncio.sleep(2 * 2**attempt * self.min_interval)
                continue
            data: list[dict[str, Any]] = body["data"]
            return data
        self.failures += 1
        return None

    def _seen(self, created: float) -> None:
        self.newest = max(self.newest, created)

    async def check_communities(self, names: list[str]) -> list[Community]:
        out = []
        for name in names:
            rows = await self._get("/search/submission/", {"subreddit": name, "size": 1})
            if rows is None:
                out.append(Community(name, exists=False, reason="archive unavailable"))
            elif not rows:
                out.append(Community(name, exists=False, reason="no posts in the archive"))
            else:
                age_days = (time.time() - float(rows[0].get("created_utc") or 0)) / 86400
                active = age_days < STALE_DAYS
                out.append(
                    Community(
                        str(rows[0].get("subreddit") or name),
                        active=active,
                        reason="" if active else "no recent posts",
                    )
                )
        return out

    async def search(self, spec: SearchSpec) -> list[Item]:
        # One search per (query, subreddit): the archive ignores sort, and site-wide search
        # returns mostly unrelated posts.
        if spec.community is None or spec.sort != "relevance" or spec.time_filter != "year":
            return []
        if self.searches >= MAX_SEARCHES:
            return []
        self.searches += 1
        query, anchors = hn_query(spec.query)
        rows = await self._get(
            "/search/submission/",
            {"q": query, "subreddit": spec.community, "size": min(100, spec.limit)},
        )
        items = []
        for d in rows or []:
            item = post_from_archive(d)
            if item and mentions_all(item.text, anchors):
                self._seen(item.created_utc)
                items.append(item)
        return items

    async def fetch_comments(self, post: Item, max_comments: int) -> list[Item]:
        link = post.id.split("t3_", 1)[-1]
        rows = await self._get("/search/comment/", {"link_id": link, "size": 100})
        out: list[Item] = []
        for d in rows or []:
            body = clean_source_text(d.get("body") or "")
            if body in GONE or d.get("author") == "AutoModerator":
                continue
            cid = str(d.get("id") or "")
            if not cid:
                continue
            created = float(d.get("created_utc") or 0)
            self._seen(created)
            out.append(
                Item(
                    id=f"reddit:t1_{cid}",
                    source="reddit",
                    kind="comment",
                    thread_id=post.id,
                    community=post.community,
                    title=post.title,
                    body=body,
                    score=int(d.get("score") or 0),
                    created_utc=created,
                    permalink=f"https://www.reddit.com/r/{post.community}/comments/{link}/_/{cid}/",
                    author=d.get("author"),
                    parent_id=str(d.get("parent_id") or ""),
                )
            )
        out.sort(key=lambda c: c.score, reverse=True)
        post.num_comments = max(post.num_comments, len(out))
        return out[:max_comments]


def post_from_archive(d: dict[str, Any]) -> Item | None:
    if d.get("over_18") or d.get("removed_by_category") or not d.get("id"):
        return None
    sub = str(d.get("subreddit") or "")
    body = clean_source_text(d.get("selftext") or "")
    if body in GONE:
        body = ""
    pid = f"reddit:t3_{d['id']}"
    link = str(d.get("permalink") or f"/r/{sub}/comments/{d['id']}/")
    return Item(
        id=pid,
        source="reddit",
        kind="post",
        thread_id=pid,
        community=sub,
        title=clean_source_text(d.get("title") or ""),
        body=body,
        score=int(d.get("score") or 0),
        created_utc=float(d.get("created_utc") or 0),
        permalink="https://www.reddit.com" + link,
        author=d.get("author"),
        num_comments=int(d.get("num_comments") or 0),
    )
