"""Runs the stages in order, persists each stage's output, and resumes where a run stopped."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from painminer import __version__
from painminer.analysis import date_range, normalize_products, product_stats
from painminer.cache import Cache
from painminer.config import Config
from painminer.cost import CostTracker
from painminer.embed import Embedder, get_embedder
from painminer.llm import LLMClient
from painminer.models import (
    DiscoveryPlan,
    Item,
    Mention,
    Pain,
    RunContext,
    RunMeta,
    Synthesis,
    Theme,
)
from painminer.pipeline.cluster import build_themes
from painminer.pipeline.collect import collect
from painminer.pipeline.discover import discover
from painminer.pipeline.extract import extract_pains
from painminer.pipeline.filter import filter_items
from painminer.pipeline.synthesize import synthesize
from painminer.prompts import prompt_versions
from painminer.run_io import (
    RunData,
    load_run,
    read_items,
    read_json,
    write_items,
    write_json,
    write_pains_csv,
)
from painminer.sources.base import Source
from painminer.textutil import slugify

STAGES = (
    "discover",
    "collect",
    "filter",
    "extract",
    "cluster",
    "synthesize",
    "personalize",
    "render",
)


class Reporter:
    """UI hooks. The CLI passes a rich-backed implementation; tests use this no-op one."""

    @contextlib.contextmanager
    def step(self, stage: str, total: int | None = None) -> Iterator[Callable[[int], None]]:
        yield lambda _n: None

    def info(self, message: str) -> None:
        pass

    def warn(self, message: str) -> None:
        pass


@dataclass
class RunOptions:
    topic: str
    threads: int = 1000
    max_comments: int = 60
    subreddits: list[str] | None = None
    queries: list[str] | None = None
    products: list[str] | None = None
    keep_usernames: bool = False
    keep_unverified: bool = False
    batch: bool = False
    budget: float = 10.0
    synthetic: bool = False
    mode: str = "run"
    compare_products: list[str] = field(default_factory=list)
    extra_params: dict[str, Any] = field(default_factory=dict)
    context: RunContext | None = None


def new_run_dir(reports_dir: Path, topic: str, today: datetime | None = None) -> Path:
    day = (today or datetime.now(UTC)).strftime("%Y-%m-%d")
    base = reports_dir / f"{slugify(topic)}-{day}"
    path, n = base, 2
    while (path / "data" / "run_meta.json").exists():
        path = base.with_name(f"{base.name}-{n}")
        n += 1
    return path


class Runner:
    def __init__(
        self,
        run_dir: Path,
        config: Config,
        llm: LLMClient,
        sources: list[Source],
        cache: Cache,
        tracker: CostTracker,
        embedder: Embedder | None = None,
        reporter: Reporter | None = None,
    ) -> None:
        self.dir = run_dir
        self.data = run_dir / "data"
        self.config = config
        self.llm = llm
        self.sources = sources
        self.cache = cache
        self.tracker = tracker
        self.embedder = embedder
        self.ui = reporter or Reporter()
        self.meta: RunMeta | None = None

    # -- meta ---------------------------------------------------------------
    def init_meta(self, opts: RunOptions) -> RunMeta:
        meta_path = self.data / "run_meta.json"
        if meta_path.exists():
            self.meta = RunMeta.model_validate(read_json(meta_path))
            # carry spend from earlier sessions of this run
            for stage, u in self.meta.usage.items():
                self.tracker.usage.setdefault(stage, u)
            return self.meta
        self.meta = RunMeta(
            version=__version__,
            topic=opts.topic,
            slug=self.dir.name,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            mode="compare" if opts.mode == "compare" else "run",
            compare_products=opts.compare_products,
            synthetic=opts.synthetic,
            context=opts.context,
            params={
                "threads": opts.threads,
                "max_comments_per_thread": opts.max_comments,
                "subreddits": opts.subreddits,
                "queries": opts.queries,
                "products": opts.products,
                "keep_usernames": opts.keep_usernames,
                "keep_unverified": opts.keep_unverified,
                "batch": opts.batch,
                "budget": opts.budget,
                "sources": [s.name for s in self.sources],
                "models": self.config.models.model_dump(),
                "embedder": self.config.embedder,
                "llm": self.llm.name,
                "prompt_versions": prompt_versions(),
                **opts.extra_params,
            },
            stages=dict.fromkeys(STAGES, "pending"),
        )
        self.save_meta()
        return self.meta

    def save_meta(self) -> None:
        assert self.meta is not None
        self.meta.usage = {k: v.model_copy() for k, v in self.tracker.usage.items()}
        write_json(self.data / "run_meta.json", self.meta)

    def _done(self, stage: str) -> bool:
        return self.meta is not None and self.meta.stages.get(stage) == "done"

    def _mark(self, stage: str, status: str = "done") -> None:
        assert self.meta is not None
        self.meta.stages[stage] = status
        # A stage that re-ran invalidates everything downstream of it.
        for later in STAGES[STAGES.index(stage) + 1 :]:
            self.meta.stages[later] = "pending"
        self.save_meta()

    def _note_partial(self, reason: str) -> None:
        assert self.meta is not None
        if not self.meta.partial:
            self.ui.warn(reason)
        self.meta.partial = True
        self.meta.partial_reason = reason

    # -- stages ---------------------------------------------------------------
    async def run(self, opts: RunOptions, plan: DiscoveryPlan | None = None) -> RunData:
        meta = self.init_meta(opts)
        meta.partial, meta.partial_reason = False, ""

        plan = await self.stage_discover(opts, plan)
        items = await self.stage_collect(opts, plan)
        relevance = await self.stage_filter(opts, items)
        pains = await self.stage_extract(opts, items, relevance, plan)
        themes = await self.stage_cluster(opts, pains)
        synthesis = await self.stage_synthesize(opts, pains, themes)
        await self.stage_personalize(opts, pains, themes)
        await self.stage_render(pains, themes, synthesis, plan)
        return load_run(self.dir)

    async def stage_discover(self, opts: RunOptions, plan: DiscoveryPlan | None) -> DiscoveryPlan:
        path = self.data / "plan.json"
        if self._done("discover") and path.exists():
            return DiscoveryPlan.model_validate(read_json(path))
        if plan is None:
            with self.ui.step("discover"):
                plan = await discover(
                    opts.topic,
                    self.llm,
                    self.config.models.discover,
                    self.sources,
                    opts.subreddits,
                    opts.queries,
                    opts.products,
                    opts.context.audience if opts.context else "",
                )
        write_json(path, plan)
        self._mark("discover")
        return plan

    async def stage_collect(self, opts: RunOptions, plan: DiscoveryPlan) -> list[Item]:
        path = self.data / "raw.jsonl"
        if self._done("collect") and path.exists():
            return read_items(path)
        with self.ui.step("collect: threads", opts.threads) as advance:
            last = 0

            def on_thread(done: int, _total: int) -> None:
                nonlocal last
                advance(done - last)
                last = done

            res = await collect(
                plan,
                self.sources,
                self.cache,
                opts.threads,
                opts.max_comments,
                opts.keep_usernames,
                on_thread=on_thread,
            )
        items = res.items
        write_items(path, items, opts.keep_usernames)
        assert self.meta is not None
        self.meta.stats.threads = len(res.posts)
        self.meta.stats.comments = len(res.comments)
        self.meta.stats.items = len(items)
        self.meta.params["searches_run"] = res.searches_run
        self.meta.params["searches_cached"] = res.searches_cached
        self._mark("collect")
        return items

    async def stage_filter(self, opts: RunOptions, items: list[Item]) -> dict[str, float]:
        path = self.data / "filter.json"
        if self._done("filter") and path.exists():
            return {k: float(v) for k, v in read_json(path)["relevant"].items()}
        n_batches = max(1, -(-len(items) // 40))
        with self.ui.step("filter", n_batches) as advance:
            res = await filter_items(
                opts.topic, items, self.llm, self.config.models.filter, on_progress=advance
            )
        relevant = {i: res.decisions[i].relevance for i in res.relevant_ids()}
        write_json(
            path,
            {
                "relevant": relevant,
                "decisions": {k: v.model_dump() for k, v in res.decisions.items()},
                "unprocessed": res.unprocessed,
            },
        )
        assert self.meta is not None
        self.meta.stats.relevant_items = len(relevant)
        if res.unprocessed:
            self._note_partial(
                f"Filtering stopped early ({len(res.unprocessed)} items not scored): "
                "budget reached or requests failed."
            )
            self._mark("filter", "partial")
        else:
            self._mark("filter")
        return relevant

    async def stage_extract(
        self, opts: RunOptions, items: list[Item], relevance: dict[str, float], plan: DiscoveryPlan
    ) -> list[Pain]:
        path = self.data / "pains.json"
        if self._done("extract") and path.exists():
            return [Pain.model_validate(x) for x in read_json(path)]
        todo = [it for it in items if it.id in relevance]
        n_batches = max(1, -(-len(todo) // 12))
        with self.ui.step("extract + verify", n_batches) as advance:
            res = await extract_pains(
                opts.topic,
                todo,
                self.llm,
                self.config.models.extract,
                plan.products,
                relevance,
                opts.keep_unverified,
                on_progress=advance,
            )
        pains = res.pains
        normalize_products(pains)
        write_json(path, [p.model_dump(mode="json") for p in pains])
        write_json(self.data / "dropped_quotes.json", res.dropped_examples)
        write_json(self.data / "mentions.json", [m.model_dump(mode="json") for m in res.mentions])
        assert self.meta is not None
        st = self.meta.stats
        st.pains_extracted = res.report.total
        st.pains_verified = res.report.verified
        st.pains_dropped = res.report.dropped
        st.date_min, st.date_max = date_range(pains)
        self.meta.params["invalid_pains"] = res.invalid_pains
        self.meta.params["mentions"] = {
            "praise": sum(m.kind == "praise" for m in res.mentions),
            "switches": sum(m.kind == "switch" for m in res.mentions),
            "dropped": res.mentions_dropped,
        }
        if res.unprocessed:
            self._note_partial(
                f"Extraction stopped early ({len(res.unprocessed)} items not processed): "
                "budget reached or requests failed."
            )
            self._mark("extract", "partial")
        else:
            self._mark("extract")
        self.ui.info(
            f"Quote verification: {res.report.verified}/{res.report.total} verified "
            f"({res.report.rate:.0%}), {res.report.dropped} dropped."
        )
        return pains

    async def stage_cluster(self, opts: RunOptions, pains: list[Pain]) -> list[Theme]:
        path = self.data / "themes.json"
        if self._done("cluster") and path.exists():
            return [Theme.model_validate(x) for x in read_json(path)]
        with self.ui.step("cluster themes"):
            embedder = self.embedder or get_embedder(
                self.config.embedder, self.config.embedding_model
            )
            usable = [p for p in pains if p.verified]
            themes = await build_themes(
                opts.topic, usable, embedder, self.llm, self.config.models.cluster
            )
        write_json(path, [t.model_dump(mode="json") for t in themes])
        assert self.meta is not None
        self.meta.stats.themes = len(themes)
        self.meta.params["embedder_used"] = embedder.name
        self._mark("cluster", "partial" if self.llm.budget_hit else "done")
        return themes

    async def stage_synthesize(
        self, opts: RunOptions, pains: list[Pain], themes: list[Theme]
    ) -> Synthesis:
        path = self.data / "synthesis.json"
        if self._done("synthesize") and path.exists():
            return Synthesis.model_validate(read_json(path))
        assert self.meta is not None
        with self.ui.step("synthesize report"):
            syn = await synthesize(
                opts.topic,
                themes,
                product_stats(pains, themes),
                self.meta.stats,
                self.llm,
                self.config.models.synthesize,
            )
        write_json(path, syn)
        self._mark("synthesize", "partial" if self.llm.budget_hit else "done")
        if self.llm.budget_hit:
            self._note_partial(
                f"Budget of ${self.tracker.budget_usd:.2f} reached; later sections were written "
                "by the rule-based fallback. Run `painminer resume` with a higher --budget."
            )
        return syn

    async def stage_personalize(
        self, opts: RunOptions, pains: list[Pain], themes: list[Theme]
    ) -> dict[str, Any]:
        from painminer.pipeline.personalize import personalize

        path = self.data / "personalize.json"
        if self._done("personalize") and path.exists():
            return dict(read_json(path))
        assert self.meta is not None
        mpath = self.data / "mentions.json"
        mentions = [Mention.model_validate(x) for x in read_json(mpath)] if mpath.exists() else []
        with self.ui.step("personalize"):
            out = await personalize(
                self.meta.topic,
                self.meta.context,
                themes,
                pains,
                mentions,
                self.llm,
                self.config.models.synthesize,
            )
        write_json(self.data / "opportunities.json", out.pop("opportunities"))
        write_json(self.data / "language_bank.json", out.pop("language_bank"))
        write_json(self.data / "personas.json", out["personas"])
        write_json(path, out)
        self._mark("personalize", "partial" if self.llm.budget_hit else "done")
        return out

    async def stage_render(
        self, pains: list[Pain], themes: list[Theme], synthesis: Synthesis, plan: DiscoveryPlan
    ) -> None:
        from painminer.render.dashboard import render_dashboard
        from painminer.render.report import render_report

        with self.ui.step("render"):
            write_pains_csv(self.data / "pains.csv", pains, themes)
            self.save_meta()
            rd = load_run(self.dir)
            render_report(rd)
            render_dashboard(rd)
        self._mark("render")
