"""Smart onboarding: work out the goal, audience and context without asking for what is known.

Resolution order, per field:

1. flags (``--goal``, ``--audience``, ``--context``, ``--product-url``, ``--competitors``),
2. a brief (``--brief "..."`` or a long topic), read by the cheap model with a confidence per
   field; values at or above :data:`CONFIDENT` count as known,
3. a previous run on the same topic (its saved answers are offered for reuse).

Only fields still missing are asked, at most three questions. Non-interactive runs never ask:
the goal defaults to ``idea`` and every assumption is printed and saved.

The resolver (:func:`resolve_context`) is a pure function so it can be tested directly; the
questions go through a :class:`Prompter` that tests replace.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from painminer import schemas
from painminer.llm import LLMClient, LLMRequest
from painminer.models import GOALS, RunContext
from painminer.prompts import load_prompt
from painminer.textutil import truncate

CONFIDENT = 0.75
MAX_QUESTIONS = 3
LONG_TOPIC_WORDS = 8
PAGE_CHARS = 8_000

GOAL_LABELS = {
    "idea": "Find a product idea worth building",
    "improve": "Improve my product (what to fix or add)",
    "compete": "Beat competitors (weak spots, why people switch)",
    "marketing": "Marketing (hooks, objections, customer language)",
}

# Free-text audience -> the user types extraction tags each pain with.
AUDIENCE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("freelancer", re.compile(r"\b(freelanc\w*|solo|contractor\w*|consultant\w*|indie)\b", re.I)),
    ("agency", re.compile(r"\b(agenc\w+|studio\w*)\b", re.I)),
    (
        "startup",
        re.compile(r"\b(startup\w*|founder\w*|small team\w*|smb\w*|small business\w*)\b", re.I),
    ),
    ("enterprise", re.compile(r"\b(enterprise\w*|corporate|large compan\w+|it team\w*)\b", re.I)),
    ("developer", re.compile(r"\b(develop\w*|engineer\w*|devs?|programmer\w*)\b", re.I)),
]


def audience_types(audience: str) -> list[str]:
    """Map a free-text audience onto USER_TYPES so pains can be weighted by who wrote them."""
    return [ut for ut, rx in AUDIENCE_RULES if rx.search(audience or "")]


@dataclass
class ContextFlags:
    goal: str | None = None
    audience: str | None = None
    context: str | None = None
    product_url: str | None = None
    competitors: list[str] | None = None
    brief: str | None = None


@dataclass
class Resolution:
    context: RunContext
    missing: list[str] = field(default_factory=list)  # fields still unknown, in ask order
    pending_confirm: list[str] = field(default_factory=list)  # fields shown on the confirm line
    short_topic: str = ""


def is_long_topic(topic: str) -> bool:
    return len(topic.split()) > LONG_TOPIC_WORDS


def _brief_value(brief: dict[str, Any] | None, key: str) -> tuple[Any, float]:
    if not brief or not isinstance(brief.get(key), dict):
        return None, 0.0
    v = brief[key].get("value")
    try:
        conf = float(brief[key].get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    if v in (None, "", []):
        return None, 0.0
    return v, conf


def resolve_context(
    flags: ContextFlags,
    brief: dict[str, Any] | None = None,
    previous: RunContext | None = None,
) -> Resolution:
    """Merge flags, a parsed brief and a previous run's answers. Pure: no I/O, no questions."""
    ctx = RunContext(brief=flags.brief or "")
    known: list[str] = []

    def take(name: str, flag_value: Any, brief_key: str | None, prev_value: Any) -> Any:
        if flag_value not in (None, "", []):
            ctx.sources[name] = "flag"
            ctx.confidence[name] = 1.0
            known.append(name)
            return flag_value
        if brief_key:
            v, conf = _brief_value(brief, brief_key)
            if v is not None and conf >= CONFIDENT:
                ctx.sources[name] = "brief"
                ctx.confidence[name] = round(conf, 2)
                known.append(name)
                return v
        if prev_value not in (None, "", []):
            ctx.sources[name] = "previous"
            known.append(name)
            return prev_value
        return None

    goal = take("goal", flags.goal, "goal", previous.goal if previous else None)
    if goal in GOALS:
        ctx.goal = goal
    else:
        ctx.sources.pop("goal", None)
        if "goal" in known:
            known.remove("goal")
    ctx.audience = (
        take("audience", flags.audience, "audience", previous.audience if previous else None) or ""
    )
    ctx.context = take("context", flags.context, None, previous.context if previous else None) or ""
    ctx.product_url = (
        take("product_url", flags.product_url, None, previous.product_url if previous else None)
        or ""
    )
    ctx.competitors = list(
        take(
            "competitors",
            flags.competitors,
            "competitors",
            previous.competitors if previous else None,
        )
        or []
    )
    ctx.product_name = (
        take("product_name", None, "product", previous.product_name if previous else None) or ""
    )
    if previous and ctx.product_url and ctx.product_url == previous.product_url:
        ctx.product_summary = previous.product_summary
        ctx.product_features = list(previous.product_features)
    ctx.audience_types = audience_types(ctx.audience)

    missing = [f for f in ("goal", "audience", "context") if f not in known]
    # Context is optional and only worth asking for when the goal needs a product.
    if "context" in missing and (
        ctx.goal not in ("improve", "compete") or ctx.product_url or ctx.product_name
    ):
        missing.remove("context")
    short = str((brief or {}).get("short_topic") or "").strip()
    return Resolution(
        ctx,
        missing[:MAX_QUESTIONS],
        [f for f in ("goal", "audience", "competitors", "product_name") if f in known],
        str(short or ""),
    )


def apply_defaults(res: Resolution) -> RunContext:
    """Non-interactive: fill what is missing with defaults and record each assumption."""
    ctx = res.context
    for f in res.missing:
        ctx.sources[f] = "default"
        if f == "goal":
            ctx.goal = "idea"
            ctx.assumptions.append(
                "Goal not given: assumed 'idea' (find something worth building)."
            )
        elif f == "audience":
            ctx.assumptions.append("Audience not given: all users are weighted equally.")
        elif f == "context":
            ctx.assumptions.append("No product description or URL: product fit is not judged.")
    res.missing = []
    return ctx


def confirm_line(ctx: RunContext, fields: list[str] | None = None) -> str:
    """The one-line summary of what was understood, e.g. ``Goal: compete · Audience: ...``."""
    show = fields or ["goal", "audience", "competitors", "product_name"]
    parts = []
    if "goal" in show:
        parts.append(f"Goal: {ctx.goal}")
    if "audience" in show and ctx.audience:
        parts.append(f"Audience: {ctx.audience}")
    if "product_name" in show and ctx.product_name:
        parts.append(f"Product: {ctx.product_name}")
    if "competitors" in show and ctx.competitors:
        label = "Competitor" if len(ctx.competitors) == 1 else "Competitors"
        parts.append(f"{label}: {', '.join(ctx.competitors)}")
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# model calls
# ---------------------------------------------------------------------------


async def read_brief(text: str, llm: LLMClient, model: str) -> dict[str, Any] | None:
    req = LLMRequest(
        stage="discover",
        task="brief",
        model=model,
        system=load_prompt("brief").text,
        user=f"Brief: {text}",
        schema=schemas.BRIEF,
        max_tokens=600,
        effort="low",
        expected_output_tokens=150,
        payload={"text": text},
    )
    res = await llm.run_one(req)
    return res.data if res.ok else None


def page_text(raw_html: str) -> str:
    """Title, meta description and visible text of a page, roughly, without a parser."""
    title = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.I | re.S)
    desc = re.search(
        r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']*)', raw_html, re.I
    )
    body = re.sub(
        r"<(script|style|noscript|svg|title)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S
    )
    body = re.sub(r"<[^>]+>", " ", body)
    parts = [title.group(1) if title else "", desc.group(1) if desc else "", body]
    text = html.unescape(" \n".join(parts))
    return truncate(re.sub(r"\s+", " ", text).strip(), PAGE_CHARS)


async def fetch_page(url: str, client: httpx.AsyncClient | None = None) -> str:
    own = client is None
    c = client or httpx.AsyncClient(
        timeout=15, follow_redirects=True, headers={"User-Agent": "painminer (product summary)"}
    )
    try:
        r = await c.get(url)
        r.raise_for_status()
        return page_text(r.text)
    finally:
        if own:
            await c.aclose()


async def summarize_product(text: str, llm: LLMClient, model: str) -> dict[str, Any]:
    req = LLMRequest(
        stage="discover",
        task="product_summary",
        model=model,
        system=load_prompt("product_summary").text,
        user=f"Page text:\n{text}",
        schema=schemas.PRODUCT_SUMMARY,
        max_tokens=800,
        effort="low",
        expected_output_tokens=250,
        payload={"text": text},
    )
    res = await llm.run_one(req)
    return res.data if res.ok and res.data else {"summary": "", "features": []}


# ---------------------------------------------------------------------------
# questions
# ---------------------------------------------------------------------------


class Prompter(Protocol):
    def confirm(self, line: str) -> bool:
        """Show the understood fields; True to continue, False to edit."""

    def goal(self, default: str) -> str: ...

    def text(self, question: str, default: str = "") -> str: ...

    def reuse(self, run_name: str, line: str) -> bool: ...


class QuestionaryPrompter:
    """Arrow-key goal choice and plain text questions, via questionary."""

    def confirm(self, line: str) -> bool:
        import questionary

        answer = questionary.text(f"{line}  [Enter to continue, e to edit]", default="").ask()
        return (answer or "").strip().lower() not in ("e", "edit")

    def goal(self, default: str) -> str:
        import questionary

        choices = [questionary.Choice(GOAL_LABELS[g], value=g) for g in GOALS]
        answer = questionary.select(
            "What is this research for?",
            choices=choices,
            default=next(c for c in choices if c.value == default),
        ).ask()
        return str(answer or default)

    def text(self, question: str, default: str = "") -> str:
        import questionary

        return str(questionary.text(question, default=default).ask() or "").strip()

    def reuse(self, run_name: str, line: str) -> bool:
        import questionary

        return bool(
            questionary.confirm(f"Reuse your answers from {run_name}? ({line})", default=True).ask()
        )


QUESTIONS = {
    "audience": "Who is it for? (e.g. freelance designers, small agencies; Enter to skip)",
    "context": "Your product: paste a URL or a one-line description (Enter to skip)",
}


def ask_missing(res: Resolution, prompter: Prompter, edit_all: bool = False) -> RunContext:
    ctx = res.context
    fields = ["goal", "audience", "context"] if edit_all else list(res.missing)
    asked = 0
    while fields and asked < MAX_QUESTIONS:
        f = fields.pop(0)
        asked += 1
        if f == "goal":
            ctx.goal = prompter.goal(ctx.goal)  # type: ignore[assignment]
            needs_product = ctx.goal in ("improve", "compete")
            if (
                needs_product
                and "context" not in fields
                and not (ctx.context or ctx.product_url or ctx.product_name)
            ):
                fields.append("context")
        elif f == "audience":
            ctx.audience = prompter.text(QUESTIONS["audience"], ctx.audience)
            ctx.audience_types = audience_types(ctx.audience)
        elif f == "context":
            answer = prompter.text(QUESTIONS["context"], ctx.product_url or ctx.context)
            if re.match(r"https?://", answer):
                ctx.product_url = answer
            else:
                ctx.context = answer
        ctx.sources[f] = "asked"
    res.missing = []
    return ctx


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


@dataclass
class Onboarded:
    context: RunContext
    topic: str
    notes: list[str] = field(default_factory=list)  # lines to print (what was understood)


async def onboard(
    topic: str,
    flags: ContextFlags,
    llm: LLMClient,
    model: str,
    previous: RunContext | None = None,
    previous_name: str = "",
    prompter: Prompter | None = None,
    offline: bool = False,
    http: httpx.AsyncClient | None = None,
) -> Onboarded:
    """Resolve the run context. ``prompter=None`` means non-interactive: never ask."""
    brief_text = flags.brief or (topic if is_long_topic(topic) else None)
    if brief_text and not flags.brief:
        flags.brief = brief_text
    brief = await read_brief(brief_text, llm, model) if brief_text else None
    notes: list[str] = []

    res = resolve_context(flags, brief)
    if previous is not None and (res.missing or not res.context.audience):
        reuse = True
        if prompter is not None:
            reuse = prompter.reuse(previous_name, confirm_line(previous))
        if reuse:
            res = resolve_context(flags, brief, previous)
            notes.append(f"Reusing answers from {previous_name}.")

    if prompter is None:
        ctx = apply_defaults(res)
    else:
        if res.pending_confirm and not prompter.confirm(
            confirm_line(res.context, res.pending_confirm)
        ):
            ctx = ask_missing(res, prompter, edit_all=True)
        else:
            ctx = ask_missing(res, prompter)

    new_topic = topic
    if is_long_topic(topic) and res.short_topic:
        new_topic = res.short_topic
        notes.append(f'Research topic: "{new_topic}" (from your brief).')

    if ctx.product_url and not ctx.product_summary:
        if offline:
            ctx.assumptions.append("Offline: the product URL was not fetched; using --context.")
        else:
            try:
                text = await fetch_page(ctx.product_url, http)
                data = await summarize_product(text, llm, model)
                ctx.product_summary = str(data.get("summary", ""))
                ctx.product_features = [str(f) for f in data.get("features", [])]
                if not ctx.product_name:
                    ctx.product_name = _name_from_url(ctx.product_url)
            except (httpx.HTTPError, ValueError) as exc:
                ctx.assumptions.append(
                    f"Could not read {ctx.product_url} ({exc.__class__.__name__})."
                )
    if ctx.context and not ctx.product_summary:
        data = await summarize_product(ctx.context, llm, model)
        ctx.product_summary = str(data.get("summary") or ctx.context)
        ctx.product_features = [str(f) for f in data.get("features", [])]
    return Onboarded(ctx, new_topic, notes)


def _name_from_url(url: str) -> str:
    host = re.sub(r"^https?://(www\.)?", "", url).split("/")[0]
    name = host.split(".")[0]
    return name[:1].upper() + name[1:]


def products_for(ctx: RunContext, products: list[str] | None) -> list[str] | None:
    """Competitors and the user's own product are always watched for, alongside --products."""
    extra = [*ctx.competitors, *([ctx.product_name] if ctx.product_name else [])]
    if not extra:
        return products
    merged: list[str] = []
    for p in [*(products or []), *extra]:
        if p and p.lower() not in {m.lower() for m in merged}:
            merged.append(p)
    return merged
