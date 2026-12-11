"""Stage 1: turn a topic into communities, search queries and named products."""

from __future__ import annotations

import re
from typing import Any

from painminer import schemas
from painminer.llm import LLMClient, LLMRequest
from painminer.models import DiscoveryPlan
from painminer.prompts import load_prompt
from painminer.sources.base import Source

MAX_COMMUNITIES = 30
MAX_QUERIES = 25


def _clean_sub(name: str) -> str:
    return re.sub(r"^/?r/", "", name.strip()).strip("/ ")


def _dedupe(values: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for v in values:
        v = v.strip()
        if v and v.lower() not in seen:
            seen[v.lower()] = v
    return list(seen.values())


def _validate(data: dict[str, Any]) -> None:
    for key in ("communities", "queries", "products"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"missing list {key!r}")
    if not data["queries"]:
        raise ValueError("no queries proposed")


async def discover(
    topic: str,
    llm: LLMClient,
    model: str,
    sources: list[Source],
    subreddits: list[str] | None = None,
    queries: list[str] | None = None,
    products: list[str] | None = None,
    audience: str = "",
) -> DiscoveryPlan:
    """Propose and verify a search plan. User overrides always win."""
    proposed: dict[str, list[str]] = {"communities": [], "queries": [], "products": []}
    if not (subreddits and queries):
        req = LLMRequest(
            stage="discover",
            task="discover",
            model=model,
            system=load_prompt("discover").text,
            user=(
                f"Topic: {topic}\n"
                + (f"Products the user cares about: {', '.join(products)}\n" if products else "")
                + (f"Audience to focus on: {audience}\n" if audience else "")
                + "\nPropose communities, queries and products."
            ),
            schema=schemas.DISCOVER,
            max_tokens=3_000,
            effort="low",
            expected_output_tokens=1_200,
            payload={"topic": topic, "products_hint": products or []},
            validate=_validate,
        )
        res = await llm.run_one(req)
        if res.ok and res.data:
            proposed = {k: [str(x) for x in res.data.get(k, [])] for k in proposed}

    plan_subs = _dedupe([_clean_sub(s) for s in (subreddits or proposed["communities"])])
    plan_queries = _dedupe(queries or proposed["queries"])[:MAX_QUERIES]
    if not plan_queries:
        plan_queries = [topic, f"{topic} alternative", f"hate {topic}", f"{topic} problems"]
    plan_products = _dedupe((products or []) + proposed["products"])

    communities: list[str] = []
    rejected: list[str] = []
    community_sources = [s for s in sources if s.has_communities]
    if community_sources and plan_subs:
        checked = await community_sources[0].check_communities(plan_subs[:MAX_COMMUNITIES])
        for c in checked:
            (communities if c.exists and c.active else rejected).append(
                c.name if c.exists and c.active else f"{c.name} ({c.reason})"
            )
    return DiscoveryPlan(
        topic=topic,
        communities=_dedupe(communities),
        queries=plan_queries,
        products=plan_products,
        rejected_communities=rejected,
    )
