"""The `painminer` command line."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.prompt import Prompt
from rich.table import Table

from painminer import __version__
from painminer.cache import Cache
from painminer.config import Config, config_path, load_config, save_config
from painminer.cost import CostTracker, estimate_run
from painminer.llm import LLMClient
from painminer.models import DiscoveryPlan, RunContext
from painminer.onboarding import (
    ContextFlags,
    QuestionaryPrompter,
    confirm_line,
    onboard,
    products_for,
)
from painminer.pipeline.runner import Reporter, Runner, RunOptions, new_run_dir
from painminer.run_io import RunData, load_run
from painminer.sources.base import Source

app = typer.Typer(
    name="painminer",
    help="Find out what people actually hate about any product category, with every quote "
    "verified.\n\nReads Reddit and Hacker News through their official APIs, extracts pain "
    "points with Claude, verifies every quote verbatim, and writes a report and dashboard.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
)
console = Console()
err = Console(stderr=True)

DEFAULT_SOURCES = "reddit,hackernews"


def bundled_fixtures() -> Path:
    return Path(str(resources.files("painminer") / "data" / "fixtures" / "pm_tools.jsonl"))


def version_callback(value: bool) -> None:
    if value:
        console.print(f"painminer {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=version_callback, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    """Pain Miner."""


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class RichReporter(Reporter):
    @contextlib.contextmanager
    def step(self, stage: str, total: int | None = None) -> Iterator[Callable[[int], None]]:
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description:<18}"),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        )
        with progress:
            task = progress.add_task(stage, total=total)
            yield lambda n: progress.advance(task, n)
            progress.update(task, completed=total or 1, total=total or 1)

    def info(self, message: str) -> None:
        console.print(f"  [dim]{message}[/dim]")

    def warn(self, message: str) -> None:
        console.print(f"  [yellow]! {message}[/yellow]")


@dataclass
class Env:
    cfg: Config
    cache: Cache
    tracker: CostTracker
    llm: LLMClient
    sources: list[Source]
    offline: bool


def build_env(
    budget: float | None = None,
    batch: bool = False,
    offline: bool = False,
    fixtures: Path | None = None,
    sources: str = DEFAULT_SOURCES,
    need_sources: bool = True,
    products: list[str] | None = None,
    host: bool = False,
) -> Env:
    cfg = load_config()
    tracker = CostTracker(budget_usd=budget if budget is not None else cfg.budget_usd)
    # Fixture runs are instant to re-read, and a persistent cache would mix fixture versions.
    cache = Cache(":memory:") if (offline or fixtures) else Cache(cfg.cache_path)
    llm: LLMClient
    srcs: list[Source] = []
    if offline or fixtures:
        from painminer.llm_offline import OfflineLLM
        from painminer.sources.fixtures import BUNDLED_PRODUCTS, FixtureSource

        if offline:
            known = products or (BUNDLED_PRODUCTS if fixtures is None else [])
            llm = OfflineLLM(tracker, products=known)
        if need_sources:
            srcs = [FixtureSource(fixtures or bundled_fixtures())]
    if host and not offline:
        from painminer.llm_offline import OfflineLLM

        llm = OfflineLLM(tracker, products=products or [])
    if not offline and not host:
        if not cfg.has_anthropic():
            err.print(
                "[red]No Anthropic API key.[/red] Set ANTHROPIC_API_KEY or run "
                "[bold]painminer init[/bold]. Try it without keys: add [bold]--offline[/bold]."
            )
            raise typer.Exit(2)
        from painminer.llm import AnthropicLLM

        llm = AnthropicLLM(cfg.anthropic_api_key, tracker, cache, cfg.concurrency, batch)
    if need_sources and not srcs:
        names = [s.strip().lower() for s in sources.split(",") if s.strip()]
        for name in names:
            if name == "reddit":
                if not cfg.has_reddit():
                    # No Reddit app: read the public PullPush archive. No account involved.
                    from painminer.sources.reddit_archive import RedditArchiveSource

                    srcs.append(RedditArchiveSource())
                    continue
                from painminer.sources.reddit import RedditSource

                srcs.append(
                    RedditSource(
                        cfg.reddit.client_id,
                        cfg.reddit.client_secret,
                        cfg.reddit.username,
                        cfg.reddit.requests_per_minute,
                    )
                )
            elif name in ("hackernews", "hn"):
                from painminer.sources.hackernews import HackerNewsSource

                srcs.append(HackerNewsSource())
            else:
                err.print(f"[red]Unknown source {name!r}.[/red] Use reddit, hackernews.")
                raise typer.Exit(2)
    return Env(cfg, cache, tracker, llm, srcs, offline)


async def _close(env: Env) -> None:
    for s in env.sources:
        await s.aclose()
    env.cache.close()


def _split(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def _fixture_params(offline: bool, fixtures: Path | None) -> dict[str, Any]:
    if fixtures:
        return {"fixtures": str(fixtures.resolve())}
    if offline:
        return {"fixtures": str(bundled_fixtures())}
    return {}


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


@app.command()
def init() -> None:
    """Save your Reddit and Anthropic credentials to ~/.painminer/config.toml.

    You need a Reddit "script" app (free, read-only) and an Anthropic API key. Keys can also
    come from REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET and ANTHROPIC_API_KEY.
    """
    cfg = load_config()
    console.print(
        Panel.fit(
            "[bold]Pain Miner setup[/bold]\n\n"
            "1. Reddit: create a [bold]script[/bold] app at https://www.reddit.com/prefs/apps\n"
            "   (name: painminer, redirect uri: http://localhost:8080). Copy the id under the\n"
            "   app name and the secret.\n"
            "2. Anthropic: create a key at https://console.anthropic.com/settings/keys\n\n"
            "Press Enter to keep a value already saved.",
            border_style="dim",
        )
    )
    cfg.reddit.client_id = (
        Prompt.ask("Reddit client id", default=cfg.reddit.client_id or "", show_default=False) or ""
    )
    cfg.reddit.client_secret = (
        Prompt.ask(
            "Reddit client secret",
            password=True,
            default=cfg.reddit.client_secret or "",
            show_default=False,
        )
        or ""
    )
    cfg.reddit.username = (
        Prompt.ask(
            "Your Reddit username (for the User-Agent, optional)", default=cfg.reddit.username or ""
        )
        or ""
    )
    cfg.anthropic_api_key = (
        Prompt.ask(
            "Anthropic API key",
            password=True,
            default=cfg.anthropic_api_key or "",
            show_default=False,
        )
        or ""
    )
    budget = Prompt.ask("Default budget per run in USD", default=str(cfg.budget_usd))
    with contextlib.suppress(ValueError):
        cfg.budget_usd = float(budget)
    path = save_config(cfg)
    console.print(f"[green]Saved[/green] {path} (readable only by you).")
    console.print('Next: [bold]painminer run "project management tools" --threads 300[/bold]')


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def print_plan(
    plan: DiscoveryPlan,
    threads: int,
    max_comments: int,
    env: Env,
    batch: bool,
    ctx: RunContext | None = None,
) -> float:
    est = estimate_run(
        threads=threads,
        comments_per_thread=min(max_comments, 12),
        n_queries=len(plan.queries),
        n_communities=len(plan.communities),
        models=env.cfg.models.model_dump(),
        requests_per_minute=env.cfg.reddit.requests_per_minute,
        batch=batch,
        llm_concurrency=env.cfg.concurrency,
    )
    subs = ", ".join(f"r/{c}" for c in plan.communities[:6])
    more = f" ... ({len(plan.communities)})" if len(plan.communities) > 6 else ""
    lines = [
        f"[bold]Topic:[/bold] {plan.topic}",
    ]
    if ctx is not None:
        lines.append(f"[bold]For:[/bold] {confirm_line(ctx)}")
    lines.append(f"[bold]Sources:[/bold] {', '.join(s.name for s in env.sources)}")
    if plan.communities:
        lines.append(f"[bold]Subreddits found:[/bold] {subs}{more}")
    if plan.rejected_communities:
        lines.append(f"[dim]Skipped: {', '.join(plan.rejected_communities[:6])}[/dim]")
    lines += [
        f"[bold]Search queries:[/bold] {len(plan.queries)}",
        f"[bold]Products:[/bold] {', '.join(plan.products[:10]) or '(none named)'}",
        f"[bold]Est. threads:[/bold] ~{threads:,} | comments: ~{est.comments:,}",
        f"[bold]Est. AI cost:[/bold] ${0 if env.offline else est.cost:.2f} "
        f"({'offline, free' if env.offline else 'your Anthropic key'}"
        f"{', batch -50%' if batch else ''}) | [bold]Est. time:[/bold] {est.minutes:.0f} min",
        f"[bold]Budget:[/bold] ${env.tracker.budget_usd:.2f} (stops gracefully with a partial "
        "report if reached)",
    ]
    console.print(Panel("\n".join(lines), title="Plan", border_style="cyan", expand=False))
    return est.cost


def print_done(rd: RunData) -> None:
    st = rd.meta.stats
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row("Threads / comments", f"{st.threads:,} / {st.comments:,}")
    t.add_row("Verified pain points", f"{st.pains_verified:,}")
    t.add_row("Quote verification", f"{st.verification_rate:.1%} ({st.pains_dropped} dropped)")
    t.add_row("Themes", str(st.themes))
    t.add_row("AI cost", f"${rd.meta.total_cost:.2f}")
    console.print(
        Panel(
            t,
            title="Done" if not rd.meta.partial else "Partial run",
            border_style="green" if not rd.meta.partial else "yellow",
            expand=False,
        )
    )
    console.print(f"[bold]Report:[/bold]    {rd.path / 'report.md'}")
    console.print(f"[bold]Dashboard:[/bold] {rd.path / 'dashboard.html'}")
    console.print(f"[bold]Data:[/bold]      {rd.path / 'data'}")
    if rd.synthesis:
        console.print(f"\n[italic]{rd.synthesis.one_line_summary}[/italic]")
    if rd.meta.partial:
        console.print(
            f"\n[yellow]{rd.meta.partial_reason}[/yellow]\n"
            f"Continue with: painminer resume {rd.path} --budget 20"
        )


async def _onboard(
    topic: str, flags: ContextFlags, env: Env, yes: bool, offline: bool
) -> tuple[RunContext, str]:
    from painminer.commands.watch import previous_run

    prev_dir = previous_run(Path(env.cfg.reports_dir), topic)
    previous: RunContext | None = None
    if prev_dir is not None:
        with contextlib.suppress(Exception):
            previous = load_run(prev_dir).meta.context
    interactive = not yes and _interactive()
    with (
        console.status("Reading your brief...")
        if (flags.brief or len(topic.split()) > 8)
        else contextlib.nullcontext()
    ):
        result = await onboard(
            topic,
            flags,
            env.llm,
            env.cfg.models.filter,
            previous=previous,
            previous_name=prev_dir.name if prev_dir else "",
            prompter=QuestionaryPrompter() if interactive else None,
            offline=offline,
        )
    for note in result.notes:
        console.print(f"[dim]{note}[/dim]")
    ctx = result.context
    if not interactive:
        console.print(f"[bold]{confirm_line(ctx)}[/bold]")
    for a in ctx.assumptions:
        console.print(f"[yellow]Assumed:[/yellow] {a}")
    return ctx, result.topic


async def _run(
    opts: RunOptions,
    env: Env,
    out: Path | None,
    yes: bool,
    dry_run: bool,
    after: Callable[[RunData, Env], Any] | None = None,
) -> RunData | None:
    reports = Path(env.cfg.reports_dir)
    run_dir = out or new_run_dir(reports, opts.topic)
    runner = Runner(
        run_dir, env.cfg, env.llm, env.sources, env.cache, env.tracker, reporter=RichReporter()
    )
    try:
        from painminer.pipeline.discover import discover

        with console.status("Planning: proposing and checking subreddits, queries, products..."):
            plan = await discover(
                opts.topic,
                env.llm,
                env.cfg.models.discover,
                env.sources,
                opts.subreddits,
                opts.queries,
                opts.products,
                opts.context.audience if opts.context else "",
            )
        print_plan(plan, opts.threads, opts.max_comments, env, opts.batch, opts.context)
        if dry_run:
            console.print("[dim]Dry run: nothing collected.[/dim]")
            return None
        if not yes and _interactive() and not typer.confirm("Proceed?", default=True):
            raise typer.Exit(1)
        rd = await runner.run(opts, plan)
        if after is not None:
            await after(rd, env)
            rd = load_run(run_dir)
        print_done(rd)
        return rd
    finally:
        await _close(env)


@app.command()
def run(
    topic: Annotated[
        str, typer.Argument(help='Product category or question, e.g. "project management tools".')
    ],
    threads: Annotated[int, typer.Option(help="How many threads to read.", min=5)] = 1000,
    subreddits: Annotated[
        str | None,
        typer.Option(help="Comma-separated subreddits; skips AI discovery of communities."),
    ] = None,
    queries: Annotated[str | None, typer.Option(help="Comma-separated search queries.")] = None,
    products: Annotated[
        str | None, typer.Option(help="Comma-separated products to watch for.")
    ] = None,
    sources: Annotated[
        str, typer.Option(help="reddit, hackernews (comma-separated).")
    ] = DEFAULT_SOURCES,
    max_comments_per_thread: Annotated[
        int, typer.Option(help="Top-scored comments kept per thread.", min=0)
    ] = 60,
    budget: Annotated[
        float | None, typer.Option(help="Max AI spend in USD (default from config, $10).")
    ] = None,
    batch: Annotated[
        bool,
        typer.Option(
            help="Use the Message Batches API: 50% cheaper, slower (good for overnight runs)."
        ),
    ] = False,
    keep_usernames: Annotated[
        bool, typer.Option(help="Store author usernames (default: u/[redacted]).")
    ] = False,
    keep_unverified: Annotated[
        bool, typer.Option(help="Keep pains whose quote failed verification, flagged.")
    ] = False,
    out: Annotated[
        Path | None, typer.Option(help="Output folder (default reports/<topic>-<date>).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Show the plan and estimate, then stop.")] = False,
    offline: Annotated[
        bool,
        typer.Option(
            help="No keys, no network: run on the bundled "
            "synthetic fixtures with rule-based extraction."
        ),
    ] = False,
    fixtures: Annotated[
        Path | None, typer.Option(help="Read items from a JSONL file instead of the APIs.")
    ] = None,
    goal: Annotated[
        str | None,
        typer.Option(help="What the research is for: idea, improve, compete or marketing."),
    ] = None,
    audience: Annotated[
        str | None, typer.Option(help='Who it is for, e.g. "freelance designers".')
    ] = None,
    context: Annotated[
        str | None, typer.Option(help="One or two lines about your product, if you have one.")
    ] = None,
    product_url: Annotated[
        str | None, typer.Option(help="Your product's URL; Pain Miner reads what it already does.")
    ] = None,
    competitors: Annotated[
        str | None, typer.Option(help="Comma-separated competitors to watch.")
    ] = None,
    brief: Annotated[
        str | None,
        typer.Option(help="Describe your goal in a sentence; skips the questions it answers."),
    ] = None,
) -> None:
    """Collect, analyze and report on a topic, shaped around your goal.

    Pain Miner asks at most three short questions (goal, audience, your product) and only for
    what flags or a --brief did not already say. With --yes or no terminal it never asks.

    Example: [bold]painminer run "project management tools" --threads 1000[/bold]
    """
    if goal and goal not in ("idea", "improve", "compete", "marketing"):
        err.print("[red]--goal must be one of: idea, improve, compete, marketing.[/red]")
        raise typer.Exit(2)
    prods = _split(products)
    env = build_env(budget, batch, offline, fixtures, sources, products=prods)
    flags = ContextFlags(
        goal=goal,
        audience=audience,
        context=context,
        product_url=product_url,
        competitors=_split(competitors),
        brief=brief,
    )
    ctx, topic = asyncio.run(_onboard(topic, flags, env, yes, offline))
    prods = products_for(ctx, prods)
    if offline and prods:
        env.llm.products = list(dict.fromkeys([*getattr(env.llm, "products", []), *prods]))  # type: ignore[attr-defined]
    opts = RunOptions(
        context=ctx,
        topic=topic,
        threads=threads,
        max_comments=max_comments_per_thread,
        subreddits=_split(subreddits),
        queries=_split(queries),
        products=prods,
        keep_usernames=keep_usernames,
        keep_unverified=keep_unverified,
        batch=batch,
        budget=env.tracker.budget_usd,
        synthetic=bool(offline or fixtures),
        extra_params=_fixture_params(offline, fixtures),
    )
    asyncio.run(_run(opts, env, out, yes, dry_run))


@app.command()
def resume(
    run_dir: Annotated[Path, typer.Argument(help="A run folder, e.g. reports/<topic>-<date>.")],
    budget: Annotated[float | None, typer.Option(help="New total budget in USD.")] = None,
) -> None:
    """Continue a run that stopped (budget reached, interrupted, or failed).

    Completed stages are skipped and every finished API call is served from the cache.
    """
    rd = load_run(run_dir)
    p = rd.meta.params
    fixtures = Path(p["fixtures"]) if p.get("fixtures") else None
    live = ",".join(x for x in p.get("sources", []) if x != "fixture") or DEFAULT_SOURCES
    env = build_env(
        budget if budget is not None else p.get("budget"),
        bool(p.get("batch")),
        p.get("llm") == "offline",
        fixtures,
        live,
        products=p.get("products"),
    )
    opts = RunOptions(
        topic=rd.meta.topic,
        threads=p.get("threads", 1000),
        max_comments=p.get("max_comments_per_thread", 60),
        subreddits=p.get("subreddits"),
        queries=p.get("queries"),
        products=p.get("products"),
        keep_usernames=bool(p.get("keep_usernames")),
        keep_unverified=bool(p.get("keep_unverified")),
        batch=bool(p.get("batch")),
        budget=env.tracker.budget_usd,
        synthetic=rd.meta.synthetic,
    )

    async def go() -> None:
        runner = Runner(
            Path(run_dir),
            env.cfg,
            env.llm,
            env.sources,
            env.cache,
            env.tracker,
            reporter=RichReporter(),
        )
        try:
            print_done(await runner.run(opts))
        finally:
            await _close(env)

    asyncio.run(go())


# ---------------------------------------------------------------------------
# skill mode: Claude is the model, no API key
# ---------------------------------------------------------------------------


@app.command()
def collect(
    topic: Annotated[
        str, typer.Argument(help='Product category, e.g. "project management tools".')
    ],
    out: Annotated[
        Path | None, typer.Option(help="Run folder (default reports/<topic>-<date>).")
    ] = None,
    threads: Annotated[int, typer.Option(help="How many threads to read.", min=5)] = 40,
    max_comments_per_thread: Annotated[
        int, typer.Option(help="Top-scored comments kept per thread.", min=0)
    ] = 25,
    sources: Annotated[
        str, typer.Option(help="hackernews, reddit. Neither needs an account or key.")
    ] = "hackernews,reddit",
    queries: Annotated[str | None, typer.Option(help="Comma-separated search queries.")] = None,
    subreddits: Annotated[str | None, typer.Option(help="Comma-separated subreddits.")] = None,
    products: Annotated[str | None, typer.Option(help="Comma-separated products.")] = None,
    goal: Annotated[str, typer.Option(help="idea, improve, compete or marketing.")] = "idea",
    audience: Annotated[str, typer.Option(help='Who it is for, e.g. "small agencies".')] = "",
    context: Annotated[str, typer.Option(help="One line about your product, if any.")] = "",
    competitors: Annotated[str | None, typer.Option(help="Comma-separated competitors.")] = None,
    fixtures: Annotated[
        Path | None, typer.Option(help="Read items from a JSONL file instead of the APIs.")
    ] = None,
) -> None:
    """Skill mode, step 1: fetch threads with no AI and write batches for Claude to read.

    Then Claude reads claude/batch-*.md, appends to claude/pains.jsonl, and runs painminer build.
    """
    from painminer.commands.skill import collect_for_host
    from painminer.onboarding import audience_types

    if goal not in ("idea", "improve", "compete", "marketing"):
        err.print("[red]--goal must be one of: idea, improve, compete, marketing.[/red]")
        raise typer.Exit(2)
    comps = _split(competitors) or []
    ctx = RunContext(
        goal=goal,
        audience=audience,
        audience_types=audience_types(audience),
        context=context,
        competitors=comps,
        sources={"goal": "flag", "audience": "flag" if audience else "default"},
    )
    prods = products_for(ctx, _split(products))
    env = build_env(None, False, False, fixtures, sources, products=prods, host=True)
    run_dir = out or new_run_dir(Path(env.cfg.reports_dir), topic)
    opts = RunOptions(
        context=ctx,
        topic=topic,
        threads=threads,
        max_comments=max_comments_per_thread,
        subreddits=_split(subreddits),
        queries=_split(queries),
        products=prods,
        budget=0.0,
        synthetic=bool(fixtures),
        extra_params={"mode": "skill", **_fixture_params(False, fixtures)},
    )

    async def go() -> None:
        runner = Runner(
            run_dir, env.cfg, env.llm, env.sources, env.cache, env.tracker, reporter=RichReporter()
        )
        try:
            items, batches = await collect_for_host(runner, opts)
        finally:
            await _close(env)
        console.print(f"[bold]Run folder:[/bold] {run_dir}")
        for src in env.sources:
            newest = getattr(src, "newest", 0.0)
            if getattr(src, "failures", 0) and not newest:
                console.print(
                    "[yellow]Reddit archive (PullPush) did not answer, so this run uses the "
                    "other sources only.[/yellow]"
                )
            elif newest:
                from datetime import UTC, datetime

                day = datetime.fromtimestamp(newest, tz=UTC).strftime("%Y-%m-%d")
                console.print(
                    f"Reddit via the PullPush public archive (no Reddit account needed); "
                    f"newest post or comment: {day}."
                )
        console.print(
            f"{len(items):,} items to read in {len(batches)} batches: {run_dir / 'claude'}"
        )
        console.print(
            "Next: read each claude/batch-*.md, follow claude/INSTRUCTIONS.md, append to "
            f"claude/pains.jsonl, then run [bold]painminer build {run_dir}[/bold]"
        )

    asyncio.run(go())


@app.command()
def build(
    run_dir: Annotated[Path, typer.Argument(help="The folder painminer collect made.")],
    status: Annotated[
        bool, typer.Option("--status", help="Only show how many items Claude has answered.")
    ] = False,
) -> None:
    """Skill mode, step 2: verify Claude's quotes, cluster, rank and render the dashboard."""
    from painminer.commands.skill import build_from_host, coverage
    from painminer.llm_host import HostLLM, load_host_extractions

    cov = coverage(run_dir)
    console.print(
        f"Claude answered {cov['answered']:,} of {cov['asked']:,} items "
        f"({cov['pains']:,} pains proposed)."
    )
    for p in cov["problems"][:10]:
        err.print(f"[yellow]{p}[/yellow]")
    if status:
        if cov["missing"]:
            console.print(f"Not answered yet, e.g.: {', '.join(cov['missing'][:5])}")
        return
    rd = load_run(run_dir)
    p = rd.meta.params
    fixtures = Path(p["fixtures"]) if p.get("fixtures") else None
    env = build_env(
        None, False, False, fixtures, need_sources=False, products=p.get("products"), host=True
    )
    ext, _ = load_host_extractions(run_dir)
    llm = HostLLM(ext, env.tracker, products=p.get("products") or [], run_dir=Path(run_dir))
    opts = RunOptions(
        context=rd.meta.context,
        topic=rd.meta.topic,
        threads=p.get("threads", 40),
        max_comments=p.get("max_comments_per_thread", 25),
        products=p.get("products"),
        budget=0.0,
        synthetic=rd.meta.synthetic,
    )

    async def go() -> None:
        runner = Runner(
            Path(run_dir), env.cfg, llm, [], env.cache, env.tracker, reporter=RichReporter()
        )
        try:
            done = await build_from_host(runner, opts)
        finally:
            await _close(env)
        print_done(done)
        if not llm.themes_named_by_claude:
            console.print(
                f"[dim]Theme names are rule-based. For better names, follow "
                f"{Path(run_dir) / 'claude' / 'THEMES.md'} and run build again.[/dim]"
            )
        if llm.fallback:
            console.print(
                f"[dim]{llm.fallback:,} items Claude did not answer used the rule-based "
                "extractor.[/dim]"
            )

    asyncio.run(go())


# ---------------------------------------------------------------------------
# follow-up commands
# ---------------------------------------------------------------------------


def _env_for(rd: RunData, offline: bool) -> Env:
    off = offline or rd.meta.params.get("llm") == "offline"
    return build_env(None, False, off, None, need_sources=False)


@app.command()
def compare(
    products: Annotated[
        list[str], typer.Argument(help='Two or more products, e.g. "ClickUp" "Asana" "Notion".')
    ],
    threads: Annotated[int, typer.Option(min=5)] = 600,
    sources: Annotated[str, typer.Option()] = DEFAULT_SOURCES,
    budget: Annotated[float | None, typer.Option()] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
    offline: Annotated[bool, typer.Option(help="Use bundled fixtures, no keys.")] = False,
    out: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Side-by-side complaint comparison of named products, with a Compare dashboard tab.

    Example: [bold]painminer compare "ClickUp" "Asana" "Notion"[/bold]
    """
    if len(products) < 2:
        err.print("[red]Give at least two products.[/red]")
        raise typer.Exit(2)
    from painminer.commands.compare import compare as do_compare
    from painminer.commands.compare import compare_queries

    env = build_env(budget, False, offline, None, sources, products=products)
    opts = RunOptions(
        topic=" vs ".join(products),
        threads=threads,
        queries=compare_queries(products),
        products=products,
        budget=env.tracker.budget_usd,
        synthetic=offline,
        mode="compare",
        compare_products=products,
    )

    async def after(rd: RunData, e: Env) -> None:
        from painminer.render.dashboard import render_dashboard

        _, path = await do_compare(rd, products, e.llm, e.cfg.models.synthesize)
        render_dashboard(load_run(rd.path))
        console.print(f"[bold]Comparison:[/bold] {path}")

    asyncio.run(_run(opts, env, out, yes, False, after))


@app.command()
def ask(
    run_dir: Annotated[Path, typer.Argument(help="A finished run folder.")],
    question: Annotated[str, typer.Argument(help="Your question, in plain English.")],
    offline: Annotated[bool, typer.Option(help="Answer with the rule-based fallback.")] = False,
) -> None:
    """Ask a question about a finished run; the answer cites verified quotes.

    Example: [bold]painminer ask reports/pm-tools-2026-12-11 "what do freelancers hate most about pricing?"[/bold]
    """
    from painminer.commands.ask import ask as do_ask

    rd = load_run(run_dir)
    env = _env_for(rd, offline)
    ans = asyncio.run(do_ask(rd, question, env.llm, env.cfg.models.ask))
    console.print(Panel(Markdown(ans.answer), title=question, border_style="cyan"))
    for c in ans.citations:
        console.print(
            f"[bold][{c['n']}][/bold] “{c['quote']}” [dim]{c['community']} · {c['link']}[/dim]"
        )
    env.cache.close()


@app.command()
def personas(
    run_dir: Annotated[Path, typer.Argument(help="A finished run folder.")],
    offline: Annotated[bool, typer.Option()] = False,
) -> None:
    """2 to 4 evidence-based personas, with counts, themes and quotes (writes personas.md)."""
    from painminer.commands.personas import personas as do_personas

    rd = load_run(run_dir)
    env = _env_for(rd, offline)
    result, path = asyncio.run(do_personas(rd, env.llm, env.cfg.models.ask))
    for p in result:
        console.print(
            f"[bold]{p['name']}[/bold] [dim]({p['user_type']}, {p['count']} pains)"
            f"[/dim]\n  {p.get('who', '')}"
        )
    console.print(f"\n[bold]Wrote[/bold] {path}")
    env.cache.close()


@app.command()
def ideas(
    run_dir: Annotated[Path, typer.Argument(help="A finished run folder.")],
    offline: Annotated[bool, typer.Option()] = False,
) -> None:
    """Product ideas ranked by evidence: who it's for, the pain, the proof, what to build first."""
    from painminer.commands.ideas import ideas as do_ideas

    rd = load_run(run_dir)
    env = _env_for(rd, offline)
    result, path = asyncio.run(do_ideas(rd, env.llm, env.cfg.models.ask))
    for n, i in enumerate(result, 1):
        console.print(
            f"[bold]{n}. {i['title']}[/bold] [dim]({i['evidence_pains']} pains, "
            f"{i['evidence_threads']} threads)[/dim]"
        )
    console.print(f"\n[bold]Wrote[/bold] {path}")
    env.cache.close()


@app.command()
def watch(
    topic: Annotated[str, typer.Argument(help="Topic to track.")],
    every: Annotated[str, typer.Option(help="Interval: 30m, 12h, 7d, 2w.")] = "7d",
    once: Annotated[bool, typer.Option(help="Run once and diff, then exit (for cron).")] = False,
    threads: Annotated[int, typer.Option(min=5)] = 500,
    sources: Annotated[str, typer.Option()] = DEFAULT_SOURCES,
    budget: Annotated[float | None, typer.Option()] = None,
    offline: Annotated[bool, typer.Option()] = False,
) -> None:
    """Re-run a topic on a schedule and diff themes against the last run (new, rising, fading).

    Example: [bold]painminer watch "project management tools" --every 7d[/bold]
    For cron, use --once: [dim]0 9 * * MON painminer watch "pm tools" --once[/dim]
    """
    from painminer.commands.watch import diff_with_previous, parse_interval

    seconds = parse_interval(every)
    while True:
        env = build_env(budget, False, offline, None, sources)
        opts = RunOptions(
            topic=topic, threads=threads, budget=env.tracker.budget_usd, synthetic=offline
        )
        rd = asyncio.run(_run(opts, env, None, True, False))
        if rd is not None:
            res = diff_with_previous(rd.path, Path(env.cfg.reports_dir))
            if res is None:
                console.print("[dim]First run for this topic; nothing to diff yet.[/dim]")
            else:
                diff, path = res
                for r in diff["themes"]:
                    if r["status"] != "steady":
                        console.print(
                            f"  [bold]{r['status']:>7}[/bold]  {r['theme']} "
                            f"[dim]({r['prev_share']:.0%} → {r['share']:.0%})[/dim]"
                        )
                console.print(f"[bold]Diff:[/bold] {path}")
                from painminer.render.dashboard import render_dashboard

                render_dashboard(load_run(rd.path))
        if once:
            return
        console.print(f"[dim]Next run in {every}. Ctrl+C to stop.[/dim]")
        time.sleep(seconds)


@app.command()
def export(
    run_dir: Annotated[Path, typer.Argument(help="A finished run folder.")],
    format: Annotated[str, typer.Option("--format", "-f", help="notion | csv | json")] = "csv",
    out: Annotated[Path | None, typer.Option(help="Output folder.")] = None,
) -> None:
    """Export a run for Notion (Markdown + CSV databases), spreadsheets or JSON pipelines."""
    from painminer.commands.export import export_run

    path = export_run(load_run(run_dir), format, out)
    console.print(f"[bold]Exported[/bold] {format} → {path}")


@app.command()
def config() -> None:
    """Show where config and cache live, and which models each stage uses."""
    cfg = load_config()
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row("Config file", str(config_path()))
    t.add_row("Cache", str(cfg.cache_path))
    t.add_row("Reddit credentials", "set" if cfg.has_reddit() else "[red]missing[/red]")
    t.add_row("Anthropic key", "set" if cfg.has_anthropic() else "[red]missing[/red]")
    t.add_row("Budget per run", f"${cfg.budget_usd:.2f}")
    t.add_row("Embedder", cfg.embedder)
    for stage, model in cfg.models.model_dump().items():
        t.add_row(f"Model: {stage}", model)
    console.print(t)


if __name__ == "__main__":  # pragma: no cover
    app()
