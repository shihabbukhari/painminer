"""Token pricing, the pre-run cost estimate and the budget enforcer."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

from painminer.models import StageUsage

# USD per million tokens (input, output). First-party Anthropic API list prices.
# Haiku 5.5 is $0.10/$0.50 for prompts up to 100K tokens; our batches stay well below that.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-fable-5-2": (8.00, 40.00),
}
FALLBACK_PRICE = (4.00, 20.00)  # unknown model: assume Opus-class pricing, never under-estimate
CACHE_WRITE_MULT = 1.25
CACHE_READ_MULT = 0.10
BATCH_DISCOUNT = 0.50


class BudgetExceededError(RuntimeError):
    """Raised when the next request would push spend past the run budget."""


def price_for(model: str) -> tuple[float, float]:
    return PRICES.get(model, FALLBACK_PRICE)


def cost_of(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    batch: bool = False,
) -> float:
    pin, pout = price_for(model)
    usd = (
        input_tokens * pin
        + cache_write_tokens * pin * CACHE_WRITE_MULT
        + cache_read_tokens * pin * CACHE_READ_MULT
        + output_tokens * pout
    ) / 1_000_000
    return usd * (BATCH_DISCOUNT if batch else 1.0)


@dataclass
class CostTracker:
    """Accumulates usage per stage and enforces the run budget.

    Thread-safe so concurrent requests can report usage from worker tasks.
    """

    budget_usd: float
    usage: dict[str, StageUsage] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _reserved: float = field(default=0.0, repr=False)

    @property
    def spent(self) -> float:
        return sum(u.cost_usd for u in self.usage.values())

    @property
    def remaining(self) -> float:
        return max(0.0, self.budget_usd - self.spent)

    def check(self, projected_usd: float = 0.0) -> None:
        """Raise if spending ``projected_usd`` more would exceed the budget."""
        if self.spent + self._reserved + projected_usd > self.budget_usd:
            raise BudgetExceededError(
                f"Budget of ${self.budget_usd:.2f} reached (spent ${self.spent:.2f})."
            )

    def reserve(self, projected_usd: float) -> None:
        """Atomically check and hold ``projected_usd`` for a request that is about to run.

        Concurrent requests each reserve before calling, so eight in-flight calls cannot all
        pass the check against the same unspent balance. Call :meth:`release` when done.
        """
        with self._lock:
            self.check(projected_usd)
            self._reserved += projected_usd

    def release(self, projected_usd: float) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - projected_usd)

    def record(
        self,
        stage: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
        batch: bool = False,
        cached: bool = False,
    ) -> float:
        with self._lock:
            u = self.usage.setdefault(stage, StageUsage())
            if cached:
                u.cached_calls += 1
                return 0.0
            usd = cost_of(
                model, input_tokens, output_tokens, cache_write_tokens, cache_read_tokens, batch
            )
            u.calls += 1
            u.input_tokens += input_tokens
            u.output_tokens += output_tokens
            u.cache_write_tokens += cache_write_tokens
            u.cache_read_tokens += cache_read_tokens
            u.cost_usd += usd
            return usd


# ---------------------------------------------------------------------------
# Pre-run estimate
# ---------------------------------------------------------------------------

# Assumptions, measured on typical Reddit software threads. Kept in one place so the README
# table, the CLI and the tests agree.
AVG_POST_TOKENS = 260
AVG_COMMENT_TOKENS = 85
FILTER_BATCH = 40
FILTER_SYSTEM_TOKENS = 1_400
FILTER_OUTPUT_PER_ITEM = 18
RELEVANT_FRACTION = 0.45
EXTRACT_BATCH = 12
EXTRACT_SYSTEM_TOKENS = 2_200
EXTRACT_OUTPUT_PER_ITEM = 140
PAINS_PER_RELEVANT_ITEM = 1.1
CLUSTER_INPUT_PER_PAIN = 35
CLUSTER_OUTPUT_TOKENS = 5_000
SYNTH_INPUT_TOKENS = 25_000
SYNTH_OUTPUT_TOKENS = 7_000
PERSONALIZE_TOKENS = (6_000, 3_000)  # theme summaries in, goal judgments out
DISCOVER_TOKENS = (1_500, 1_500)
SEARCH_PAGE_SIZE = 100


@dataclass
class Estimate:
    threads: int
    comments: int
    search_requests: int
    thread_requests: int
    tokens_in: dict[str, int]
    tokens_out: dict[str, int]
    cost_by_stage: dict[str, float]
    minutes: float

    @property
    def cost(self) -> float:
        return sum(self.cost_by_stage.values())

    @property
    def total_requests(self) -> int:
        return self.search_requests + self.thread_requests


def estimate_run(
    threads: int,
    comments_per_thread: int,
    n_queries: int,
    n_communities: int,
    models: dict[str, str],
    requests_per_minute: int = 90,
    batch: bool = False,
    llm_concurrency: int = 8,
) -> Estimate:
    """Estimate tokens, cost and wall time for a run before anything is spent.

    ``comments_per_thread`` is the expected number of comments kept per thread (the
    configured cap, discounted because many threads have fewer comments).
    """
    comments = threads * comments_per_thread
    items = threads + comments
    content_tokens = threads * AVG_POST_TOKENS + comments * AVG_COMMENT_TOKENS

    filter_calls = math.ceil(items / FILTER_BATCH)
    f_in = content_tokens + filter_calls * FILTER_SYSTEM_TOKENS
    f_out = items * FILTER_OUTPUT_PER_ITEM

    relevant = int(items * RELEVANT_FRACTION)
    relevant_tokens = int(content_tokens * RELEVANT_FRACTION)
    extract_calls = math.ceil(relevant / EXTRACT_BATCH) if relevant else 0
    e_in = relevant_tokens + extract_calls * EXTRACT_SYSTEM_TOKENS
    e_out = relevant * EXTRACT_OUTPUT_PER_ITEM

    pains = int(relevant * PAINS_PER_RELEVANT_ITEM)
    c_in = min(pains, 2_500) * CLUSTER_INPUT_PER_PAIN + 2_000
    c_out = CLUSTER_OUTPUT_TOKENS

    tin = {
        "discover": DISCOVER_TOKENS[0],
        "filter": f_in,
        "extract": e_in,
        "cluster": c_in,
        "synthesize": SYNTH_INPUT_TOKENS,
        "personalize": PERSONALIZE_TOKENS[0],
    }
    tout = {
        "discover": DISCOVER_TOKENS[1],
        "filter": f_out,
        "extract": e_out,
        "cluster": c_out,
        "synthesize": SYNTH_OUTPUT_TOKENS,
        "personalize": PERSONALIZE_TOKENS[1],
    }
    costs: dict[str, float] = {}
    for stage in tin:
        model = models.get(stage) or models.get("synthesize", "claude-sonnet-5-5")
        bulk = batch and stage in {"filter", "extract"}
        costs[stage] = cost_of(model, tin[stage], tout[stage], batch=bulk)

    # Collection: subreddit searches stop early once the candidate pool is big enough, so we
    # budget about 1.5 candidate pages per wanted thread page, capped by the full search grid.
    grid = n_queries * (n_communities + 1) * 2 * 2  # (subs + site-wide) x 2 time filters x 2 sorts
    needed_pages = math.ceil(threads * 3 / SEARCH_PAGE_SIZE) + n_communities
    search_requests = min(grid, max(needed_pages, n_queries * 2))
    thread_requests = threads
    collect_minutes = (search_requests + thread_requests + n_communities) / requests_per_minute
    llm_seconds = (filter_calls + extract_calls) * 6 / llm_concurrency + 90
    minutes = collect_minutes + llm_seconds / 60
    if batch:
        minutes += 30  # Message Batches usually finish well under an hour

    return Estimate(
        threads=threads,
        comments=comments,
        search_requests=search_requests,
        thread_requests=thread_requests,
        tokens_in=tin,
        tokens_out=tout,
        cost_by_stage=costs,
        minutes=minutes,
    )
