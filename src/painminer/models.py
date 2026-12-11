"""Pydantic schemas for everything Pain Miner reads, extracts and writes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Category = Literal[
    "pricing",
    "complexity",
    "performance",
    "missing_feature",
    "reliability",
    "support",
    "integration",
    "ux",
    "other",
]
CATEGORIES: tuple[str, ...] = (
    "pricing",
    "complexity",
    "performance",
    "missing_feature",
    "reliability",
    "support",
    "integration",
    "ux",
    "other",
)
UserType = Literal["freelancer", "agency", "startup", "enterprise", "developer", "unknown"]
USER_TYPES: tuple[str, ...] = (
    "freelancer",
    "agency",
    "startup",
    "enterprise",
    "developer",
    "unknown",
)

REDACTED = "u/[redacted]"


class Item(BaseModel):
    """One collected post or comment, normalized across sources."""

    model_config = ConfigDict(frozen=False)

    id: str  # globally unique, prefixed with the source, e.g. "reddit:t1_abc"
    source: str  # "reddit" | "hackernews" | "fixture"
    kind: Literal["post", "comment"]
    thread_id: str  # id of the root post (equal to id for posts)
    community: str  # subreddit name without "r/", or "hackernews"
    title: str = ""
    body: str = ""
    score: int = 0
    created_utc: float = 0.0
    permalink: str = ""
    author: str | None = None
    parent_id: str | None = None
    num_comments: int = 0

    @property
    def text(self) -> str:
        """The text the model reads and quotes are verified against."""
        if self.kind == "post" and self.title:
            return f"{self.title}\n\n{self.body}".strip()
        return self.body

    @property
    def created(self) -> datetime:
        return datetime.fromtimestamp(self.created_utc, tz=UTC)

    @property
    def display_community(self) -> str:
        return f"r/{self.community}" if self.source in ("reddit", "fixture") else self.community


class FilterDecision(BaseModel):
    id: str
    relevant: bool
    relevance: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class PainPoint(BaseModel):
    """The strict extraction schema the cheap model must return per pain."""

    model_config = ConfigDict(extra="ignore")

    pain: str = Field(min_length=5)
    quote: str = Field(min_length=8)
    category: Category = "other"
    products_mentioned: list[str] = Field(default_factory=list)
    severity: int = Field(ge=1, le=5)
    wish: str | None = None
    willingness_to_pay_signal: bool = False
    switching_signal: bool = False
    user_type: UserType = "unknown"

    @field_validator("wish", mode="before")
    @classmethod
    def _empty_wish(cls, v: Any) -> Any:
        if isinstance(v, str) and v.strip().lower() in {"", "none", "null", "n/a"}:
            return None
        return v

    @field_validator("products_mentioned", mode="before")
    @classmethod
    def _clean_products(cls, v: Any) -> Any:
        if not isinstance(v, list):
            return []
        seen: list[str] = []
        for p in v:
            if isinstance(p, str) and p.strip() and p.strip() not in seen:
                seen.append(p.strip())
        return seen


class Pain(PainPoint):
    """An extracted pain point plus provenance and verification status."""

    id: str
    item_id: str
    thread_id: str
    source: str
    community: str
    permalink: str
    created_utc: float
    item_score: int = 0
    relevance: float = 1.0
    verified: bool = False

    @property
    def month(self) -> str:
        return datetime.fromtimestamp(self.created_utc, tz=UTC).strftime("%Y-%m")

    @property
    def display_community(self) -> str:
        return f"r/{self.community}" if self.source in ("reddit", "fixture") else self.community


class Mention(BaseModel):
    """A verified sentence about a product that is not a pain: praise, or a switch.

    Praise feeds the "how well do current products solve this" estimate; switches feed the
    "why people switch and to what" analysis. Both carry the same provenance as a pain.
    """

    kind: Literal["praise", "switch"]
    quote: str
    product: str = ""  # praised product, or the product people left
    to_product: str = ""  # switch destination ("" when unknown)
    status: Literal["switched", "considering", ""] = ""
    item_id: str
    thread_id: str
    source: str
    community: str
    permalink: str
    created_utc: float
    verified: bool = True

    @property
    def display_community(self) -> str:
        return f"r/{self.community}" if self.source in ("reddit", "fixture") else self.community


class QuoteRef(BaseModel):
    pain_id: str
    quote: str
    pain: str
    permalink: str
    community: str
    severity: int
    products: list[str] = Field(default_factory=list)
    user_type: str = "unknown"
    created_utc: float = 0.0


class Theme(BaseModel):
    id: str
    name: str
    summary: str
    wish_summary: str = ""
    sentiment: str = "negative"
    # Skill mode: what Claude suggests building for this theme (empty in API mode).
    build_first: str = ""
    pain_ids: list[str] = Field(default_factory=list)
    count: int = 0
    unique_threads: int = 0
    severity_avg: float = 0.0
    top_products: list[tuple[str, int]] = Field(default_factory=list)
    categories: dict[str, int] = Field(default_factory=dict)
    user_types: dict[str, int] = Field(default_factory=dict)
    wtp_count: int = 0
    switching_count: int = 0
    trend: dict[str, int] = Field(default_factory=dict)
    top_quotes: list[QuoteRef] = Field(default_factory=list)

    @property
    def score(self) -> float:
        """Frequency x severity, used for ranking findings."""
        return self.count * self.severity_avg

    @property
    def primary_category(self) -> str:
        if not self.categories:
            return "other"
        return max(self.categories.items(), key=lambda kv: kv[1])[0]


class Finding(BaseModel):
    title: str
    detail: str
    theme_ids: list[str] = Field(default_factory=list)


class Opportunity(BaseModel):
    title: str
    gap: str
    who: str = ""
    theme_ids: list[str] = Field(default_factory=list)
    evidence_pains: int = 0
    evidence_threads: int = 0
    score: float = 0.0


class ProductStat(BaseModel):
    name: str
    mentions: int
    severity_avg: float
    top_themes: list[tuple[str, int]] = Field(default_factory=list)
    top_complaints: list[str] = Field(default_factory=list)
    switching_count: int = 0
    note: str = ""


class Synthesis(BaseModel):
    one_line_summary: str
    findings: list[Finding] = Field(default_factory=list)
    opportunities: list[Opportunity] = Field(default_factory=list)
    product_notes: dict[str, str] = Field(default_factory=dict)
    wtp_summary: str = ""
    switching_summary: str = ""


class DiscoveryPlan(BaseModel):
    topic: str
    communities: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    products: list[str] = Field(default_factory=list)
    rejected_communities: list[str] = Field(default_factory=list)


class StageUsage(BaseModel):
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0


class RunStats(BaseModel):
    threads: int = 0
    comments: int = 0
    items: int = 0
    relevant_items: int = 0
    pains_extracted: int = 0
    pains_verified: int = 0
    pains_dropped: int = 0
    themes: int = 0
    date_min: str | None = None
    date_max: str | None = None

    @property
    def verification_rate(self) -> float:
        if self.pains_extracted == 0:
            return 0.0
        return self.pains_verified / self.pains_extracted


Goal = Literal["idea", "improve", "compete", "marketing"]
GOALS: tuple[str, ...] = ("idea", "improve", "compete", "marketing")


class RunContext(BaseModel):
    """Who the research is for and why: resolved once by onboarding, saved in run_meta.json."""

    goal: Goal = "idea"
    audience: str = ""
    audience_types: list[str] = Field(default_factory=list)  # mapped onto USER_TYPES
    context: str = ""
    product_name: str = ""
    product_url: str = ""
    product_summary: str = ""
    product_features: list[str] = Field(default_factory=list)
    competitors: list[str] = Field(default_factory=list)
    brief: str = ""
    # Where each field came from: flag, brief, previous, asked or default.
    sources: dict[str, str] = Field(default_factory=dict)
    confidence: dict[str, float] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)


class RunMeta(BaseModel):
    version: str
    topic: str
    slug: str
    created_at: str
    mode: Literal["run", "compare"] = "run"
    compare_products: list[str] = Field(default_factory=list)
    synthetic: bool = False
    params: dict[str, Any] = Field(default_factory=dict)
    stages: dict[str, str] = Field(default_factory=dict)  # stage -> "done" | "partial" | "pending"
    usage: dict[str, StageUsage] = Field(default_factory=dict)
    stats: RunStats = Field(default_factory=RunStats)
    partial: bool = False
    partial_reason: str = ""
    context: RunContext | None = None

    @property
    def total_cost(self) -> float:
        return sum(u.cost_usd for u in self.usage.values())
