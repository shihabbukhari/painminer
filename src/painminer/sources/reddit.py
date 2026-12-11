"""Reddit via the official OAuth API (app-only, read-only "script" app credentials).

- Authenticates with the client-credentials grant against ``/api/v1/access_token``.
- Sends a descriptive User-Agent, as Reddit's API rules require.
- Throttles from the ``X-Ratelimit-*`` response headers and a requests-per-minute ceiling kept
  under the free-tier limit (100 QPM), and backs off exponentially on 429 and 5xx.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any

import httpx

from painminer import __version__
from painminer.models import Item
from painminer.sources.base import Community, SearchSpec, Source
from painminer.textutil import clean_source_text

log = logging.getLogger(__name__)

TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
API = "https://oauth.reddit.com"
MIN_SUBSCRIBERS = 500
ACTIVE_WITHIN_DAYS = 120
MAX_RETRIES = 6


class RateLimiter:
    """Spaces requests evenly and obeys Reddit's remaining/reset headers."""

    def __init__(self, requests_per_minute: int = 90) -> None:
        self.interval = 60.0 / requests_per_minute
        self._next = 0.0
        self._lock = asyncio.Lock()
        self.remaining: float | None = None
        self.reset_at: float = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self.remaining is not None and self.remaining < 2 and self.reset_at > now:
                await asyncio.sleep(self.reset_at - now + 0.5)
                self.remaining = None
                now = time.monotonic()
            delay = self._next - now
            if delay > 0:
                await asyncio.sleep(delay)
            self._next = max(now, self._next) + self.interval

    def update(self, headers: httpx.Headers) -> None:
        try:
            if "x-ratelimit-remaining" in headers:
                self.remaining = float(headers["x-ratelimit-remaining"])
            if "x-ratelimit-reset" in headers:
                self.reset_at = time.monotonic() + float(headers["x-ratelimit-reset"])
        except ValueError:
            pass


def user_agent(username: str) -> str:
    who = f" (by /u/{username})" if username else ""
    return f"python:painminer:{__version__}{who}"


class RedditSource(Source):
    name = "reddit"
    has_communities = True

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        username: str = "",
        requests_per_minute: int = 90,
        client: httpx.AsyncClient | None = None,
        sleep_base: float = 1.0,
    ) -> None:
        if not client_id or not client_secret:
            raise ValueError("Reddit client id and secret are required. Run `painminer init`.")
        self.client_id = client_id
        self.client_secret = client_secret
        self.http = client or httpx.AsyncClient(timeout=30.0)
        self.headers = {"User-Agent": user_agent(username)}
        self.limiter = RateLimiter(requests_per_minute)
        self._token: str | None = None
        self._token_expiry = 0.0
        self.sleep_base = sleep_base
        self.requests_made = 0

    async def aclose(self) -> None:
        await self.http.aclose()

    # -- auth ------------------------------------------------------------------
    async def _ensure_token(self) -> str:
        if self._token and time.time() < self._token_expiry - 60:
            return self._token
        resp = await self.http.post(
            TOKEN_URL,
            auth=(self.client_id, self.client_secret),
            data={"grant_type": "client_credentials"},
            headers=self.headers,
        )
        if resp.status_code == 401:
            raise PermissionError("Reddit rejected the client id/secret. Run `painminer init`.")
        resp.raise_for_status()
        data = resp.json()
        token = data.get("access_token")
        if not token:
            raise PermissionError(f"Reddit did not return an access token: {data}")
        self._token = str(token)
        self._token_expiry = time.time() + float(data.get("expires_in", 3600))
        return self._token

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET an API path with throttling, auth refresh and backoff."""
        for attempt in range(MAX_RETRIES):
            await self.limiter.wait()
            token = await self._ensure_token()
            headers = {**self.headers, "Authorization": f"bearer {token}"}
            try:
                resp = await self.http.get(
                    f"{API}{path}", params={**(params or {}), "raw_json": 1}, headers=headers
                )
            except httpx.TransportError as exc:
                log.debug("network error on %s: %s", path, exc)
                await self._backoff(attempt)
                continue
            self.requests_made += 1
            self.limiter.update(resp.headers)
            if resp.status_code == 401:
                self._token = None
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = resp.headers.get("retry-after")
                await self._backoff(attempt, float(retry_after) if retry_after else None)
                continue
            if resp.status_code in (403, 404):
                return None
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"Reddit request failed after {MAX_RETRIES} attempts: {path}")

    async def _backoff(self, attempt: int, retry_after: float | None = None) -> None:
        delay = retry_after if retry_after else self.sleep_base * (2**attempt)
        await asyncio.sleep(min(120.0, delay) + random.uniform(0, self.sleep_base / 2))

    # -- communities -------------------------------------------------------------
    async def check_communities(self, names: list[str]) -> list[Community]:
        out = []
        for name in names:
            out.append(await self._check(name))
        return out

    async def _check(self, name: str) -> Community:
        data = await self.get(f"/r/{name}/about")
        if not data or data.get("kind") != "t5":
            return Community(name=name, exists=False, active=False, reason="not found")
        d = data["data"]
        real = str(d.get("display_name") or name)
        subs = int(d.get("subscribers") or 0)
        if d.get("subreddit_type") not in ("public", "restricted"):
            return Community(real, True, False, subs, "private")
        if d.get("over18"):
            return Community(real, True, False, subs, "NSFW")
        if subs < MIN_SUBSCRIBERS:
            return Community(real, True, False, subs, f"only {subs} subscribers")
        # Activity: newest post must be recent.
        new = await self.get(f"/r/{real}/new", {"limit": 1})
        children = (new or {}).get("data", {}).get("children", [])
        if children:
            age_days = (time.time() - float(children[0]["data"]["created_utc"])) / 86400
            if age_days > ACTIVE_WITHIN_DAYS:
                return Community(real, True, False, subs, f"no posts in {int(age_days)} days")
        return Community(real, True, True, subs)

    # -- search ------------------------------------------------------------------
    async def search(self, spec: SearchSpec) -> list[Item]:
        path = f"/r/{spec.community}/search" if spec.community else "/search"
        params: dict[str, Any] = {
            "q": spec.query,
            "sort": spec.sort,
            "t": spec.time_filter,
            "type": "link",
            "limit": min(100, spec.limit),
        }
        if spec.community:
            params["restrict_sr"] = 1
        items: list[Item] = []
        after: str | None = None
        while len(items) < spec.limit:
            if after:
                params["after"] = after
            data = await self.get(path, params)
            if not data:
                break
            listing = data.get("data", {})
            for child in listing.get("children", []):
                if child.get("kind") == "t3":
                    item = post_from_api(child["data"])
                    if item is not None:
                        items.append(item)
            after = listing.get("after")
            if not after:
                break
        return items[: spec.limit]

    async def fetch_comments(self, post: Item, max_comments: int) -> list[Item]:
        base_id = post.id.split("_", 1)[-1]
        data = await self.get(
            f"/comments/{base_id}", {"limit": max(max_comments * 2, 50), "sort": "top", "depth": 6}
        )
        if not data or not isinstance(data, list) or len(data) < 2:
            return []
        comments: list[Item] = []
        _walk(data[1].get("data", {}).get("children", []), post, comments)
        comments.sort(key=lambda c: c.score, reverse=True)
        return comments[:max_comments]


def post_from_api(d: dict[str, Any]) -> Item | None:
    if d.get("removed_by_category") or d.get("over_18"):
        return None
    body = clean_source_text(d.get("selftext") or "")
    if body in ("[deleted]", "[removed]"):
        body = ""
    pid = f"reddit:t3_{d['id']}"
    return Item(
        id=pid,
        source="reddit",
        kind="post",
        thread_id=pid,
        community=str(d.get("subreddit") or ""),
        title=clean_source_text(d.get("title") or ""),
        body=body,
        score=int(d.get("score") or 0),
        created_utc=float(d.get("created_utc") or 0),
        permalink="https://www.reddit.com" + str(d.get("permalink") or ""),
        author=d.get("author"),
        num_comments=int(d.get("num_comments") or 0),
    )


def _walk(children: list[dict[str, Any]], post: Item, out: list[Item]) -> None:
    for child in children:
        if child.get("kind") != "t1":
            continue  # skip "more" stubs
        d = child.get("data", {})
        body = clean_source_text(d.get("body") or "")
        if body and body not in ("[deleted]", "[removed]") and d.get("author") != "AutoModerator":
            out.append(
                Item(
                    id=f"reddit:t1_{d['id']}",
                    source="reddit",
                    kind="comment",
                    thread_id=post.id,
                    community=post.community,
                    title=post.title,
                    body=body,
                    score=int(d.get("score") or 0),
                    created_utc=float(d.get("created_utc") or 0),
                    permalink="https://www.reddit.com" + str(d.get("permalink") or ""),
                    author=d.get("author"),
                    parent_id=d.get("parent_id"),
                )
            )
        replies = d.get("replies")
        if isinstance(replies, dict):
            _walk(replies.get("data", {}).get("children", []), post, out)
