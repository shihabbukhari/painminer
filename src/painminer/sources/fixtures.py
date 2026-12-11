"""A source backed by a JSONL file of items. Powers tests, the example and --offline runs."""

from __future__ import annotations

import json
from pathlib import Path

from painminer.models import Item
from painminer.sources.base import Community, SearchSpec, Source

# Products in the bundled synthetic fixtures (keep in sync with scripts/make_fixtures.py).
# Offline runs use these the way a live run uses the products the AI proposes.
BUNDLED_PRODUCTS = [
    "ClickUp",
    "Asana",
    "Notion",
    "Jira",
    "Monday.com",
    "Trello",
    "Basecamp",
    "Linear",
]

_STOP = {"to", "from", "with", "the", "a", "of", "for", "is", "it", "vs", "and", "or", "in"}


class FixtureSource(Source):
    name = "fixture"
    has_communities = True

    def __init__(self, path: Path | str) -> None:
        self.items: list[Item] = []
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.items.append(Item.model_validate(json.loads(line)))
        self.posts = [i for i in self.items if i.kind == "post"]
        self.communities = sorted({i.community for i in self.items})

    async def check_communities(self, names: list[str]) -> list[Community]:
        known = {c.lower(): c for c in self.communities}
        return [
            Community(known[n.lower()])
            if n.lower() in known
            else Community(n, exists=False, active=False, reason="not in fixtures")
            for n in names
        ]

    async def search(self, spec: SearchSpec) -> list[Item]:
        words = [w for w in spec.query.lower().split() if w not in _STOP]
        hits = []
        for p in self.posts:
            if spec.community and p.community.lower() != spec.community.lower():
                continue
            text = (p.title + " " + p.body).lower()
            if any(w in text for w in words):
                hits.append(p)
        if spec.sort == "top":
            hits.sort(key=lambda p: p.score, reverse=True)
        return hits[: spec.limit]

    async def fetch_comments(self, post: Item, max_comments: int) -> list[Item]:
        cs = [i for i in self.items if i.kind == "comment" and i.thread_id == post.id]
        cs.sort(key=lambda c: c.score, reverse=True)
        return cs[:max_comments]
