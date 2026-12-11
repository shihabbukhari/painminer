"""Hacker News via the public Algolia search API (no key needed)."""

from __future__ import annotations

import asyncio
import html
import re
from typing import Any

import httpx

from painminer import __version__
from painminer.models import Item
from painminer.sources.base import SearchSpec, Source
from painminer.textutil import clean_source_text

ALGOLIA = "https://hn.algolia.com/api/v1"
YEAR = 365 * 24 * 3600
# HN is much smaller than Reddit: look back three years and keep only threads people discussed.
HN_LOOKBACK = 3 * YEAR
MIN_COMMENTS = 5
# Reddit-style phrasing ("switching from X", "hate X") makes Algolia match loosely on HN.
FILLER = {
    "hate",
    "hating",
    "frustrated",
    "frustrating",
    "problem",
    "problems",
    "with",
    "from",
    "switching",
    "switch",
    "to",
    "too",
    "expensive",
    "is",
    "my",
    "i",
    "the",
    "a",
    "of",
    "for",
}
GENERIC = {"alternative", "alternatives", "tool", "tools", "software", "app", "apps", "platform"}


def hn_query(query: str) -> tuple[str, list[str]]:
    """Strip filler words; return the query to send and the words a hit must mention."""
    words = re.findall(r"[\w.+#-]+", query.lower())
    core = [w for w in words if w not in FILLER] or words
    anchors = [w for w in core if w not in GENERIC] or core
    return " ".join(core), anchors


def mentions_all(text: str, words: list[str]) -> bool:
    low = text.lower()
    return all(re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", low) for w in words)


_TAG = re.compile(r"<[^>]+>")


def hn_text(raw: str | None) -> str:
    """Convert HN's HTML comment text to plain text."""
    if not raw:
        return ""
    t = raw.replace("<p>", "\n\n").replace("<br>", "\n")
    t = _TAG.sub("", t)
    return clean_source_text(html.unescape(t))


class HackerNewsSource(Source):
    name = "hackernews"
    has_communities = False
    search_version = "3"

    def __init__(self, client: httpx.AsyncClient | None = None, min_interval: float = 0.2) -> None:
        self.http = client or httpx.AsyncClient(
            timeout=30.0, headers={"User-Agent": f"painminer/{__version__}"}
        )
        self.min_interval = min_interval
        self._lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self.http.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        async with self._lock:  # Algolia allows ~10k requests/hour; stay polite
            await asyncio.sleep(self.min_interval)
        for attempt in range(4):
            try:
                resp = await self.http.get(f"{ALGOLIA}{path}", params=params)
            except httpx.TransportError:
                await asyncio.sleep(2**attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                await asyncio.sleep(2**attempt)
                continue
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json()
        return None

    async def search(self, spec: SearchSpec) -> list[Item]:
        # Always rank by relevance: search_by_date returns the newest loose matches, which
        # on HN are mostly unrelated Show HN posts.
        query, anchors = hn_query(spec.query)
        filters = [f"num_comments>={MIN_COMMENTS}"]
        if spec.time_filter != "all":
            import time

            filters.append(f"created_at_i>{int(time.time() - HN_LOOKBACK)}")
        params: dict[str, Any] = {
            "query": query,
            "tags": "story",
            "hitsPerPage": min(100, spec.limit),
            "numericFilters": ",".join(filters),
        }
        path = "/search"
        data = await self._get(path, params)
        items = []
        for hit in (data or {}).get("hits", []):
            oid = hit.get("objectID")
            if not oid:
                continue
            title = clean_source_text(hit.get("title") or "")
            body = hn_text(hit.get("story_text"))
            # The title must name the topic; Ask/Tell HN posts may name it in their text.
            text_post = title.lower().startswith(("ask hn", "tell hn"))
            if not mentions_all(f"{title}\n{body}" if text_post else title, anchors):
                continue
            pid = f"hackernews:{oid}"
            items.append(
                Item(
                    id=pid,
                    source="hackernews",
                    kind="post",
                    thread_id=pid,
                    community="hackernews",
                    title=title,
                    body=body,
                    score=int(hit.get("points") or 0),
                    created_utc=float(hit.get("created_at_i") or 0),
                    permalink=f"https://news.ycombinator.com/item?id={oid}",
                    author=hit.get("author"),
                    num_comments=int(hit.get("num_comments") or 0),
                )
            )
        return items

    async def fetch_comments(self, post: Item, max_comments: int) -> list[Item]:
        oid = post.id.split(":", 1)[1]
        data = await self._get(f"/items/{oid}")
        if not data:
            return []
        out: list[Item] = []

        def walk(children: list[dict[str, Any]]) -> None:
            for c in children:
                text = hn_text(c.get("text"))
                if text and c.get("type") == "comment":
                    out.append(
                        Item(
                            id=f"hackernews:{c['id']}",
                            source="hackernews",
                            kind="comment",
                            thread_id=post.id,
                            community="hackernews",
                            title=post.title,
                            body=text,
                            score=int(c.get("points") or 0),
                            created_utc=float(c.get("created_at_i") or 0),
                            permalink=f"https://news.ycombinator.com/item?id={c['id']}",
                            author=c.get("author"),
                            parent_id=str(c.get("parent_id") or ""),
                        )
                    )
                walk(c.get("children") or [])

        walk(data.get("children") or [])
        # HN hides comment points; keep thread order (top-level first) as the ranking.
        return out[:max_comments]
