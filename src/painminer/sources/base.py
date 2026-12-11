"""The Source interface. Add a new source (App Store reviews, G2...) by implementing it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from painminer.models import Item


@dataclass(frozen=True)
class Community:
    """A place to search: a subreddit, or the whole of a site."""

    name: str
    exists: bool = True
    active: bool = True
    subscribers: int = 0
    reason: str = ""


@dataclass(frozen=True)
class SearchSpec:
    query: str
    community: str | None  # None means site-wide
    time_filter: str = "year"  # "year" | "all"
    sort: str = "relevance"  # "relevance" | "top"
    limit: int = 100

    def key(self, source: str) -> str:
        return "|".join(
            [
                source,
                self.query.lower(),
                self.community or "*",
                self.time_filter,
                self.sort,
                str(self.limit),
            ]
        )


class Source(ABC):
    """A collector backend."""

    name: str = "base"
    #: Whether the source has communities (subreddits) worth verifying and searching inside.
    has_communities: bool = False
    # Bump when a source changes how it searches, so cached results from before are not reused.
    search_version: str = "1"

    async def check_communities(self, names: list[str]) -> list[Community]:
        """Verify that proposed communities exist and are active. Default: accept all."""
        return [Community(name=n) for n in names]

    @abstractmethod
    async def search(self, spec: SearchSpec) -> list[Item]:
        """Return matching posts (``kind == "post"``)."""

    @abstractmethod
    async def fetch_comments(self, post: Item, max_comments: int) -> list[Item]:
        """Return up to ``max_comments`` comments for a thread, highest score first."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""
