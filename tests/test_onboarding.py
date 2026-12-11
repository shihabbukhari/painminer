from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from painminer.cli import app
from painminer.llm_offline import OfflineLLM
from painminer.models import RunContext
from painminer.onboarding import (
    CONFIDENT,
    ContextFlags,
    apply_defaults,
    ask_missing,
    audience_types,
    confirm_line,
    onboard,
    page_text,
    products_for,
    resolve_context,
)
from painminer.run_io import load_run

from .conftest import PRODUCTS


def brief(
    goal: str = "",
    gc: float = 0.9,
    audience: str = "",
    ac: float = 0.9,
    comps: list[str] | None = None,
    product: str = "",
) -> dict[str, object]:
    return {
        "short_topic": "client portal software",
        "goal": {"value": goal, "confidence": gc},
        "audience": {"value": audience, "confidence": ac},
        "product": {"value": product, "confidence": 0.9 if product else 0.0},
        "competitors": {"value": comps or [], "confidence": 0.9 if comps else 0.0},
    }


class FakePrompter:
    def __init__(
        self,
        goal: str = "improve",
        texts: list[str] | None = None,
        confirm: bool = True,
        reuse: bool = True,
    ) -> None:
        self._goal, self.texts, self._confirm, self._reuse = goal, list(texts or []), confirm, reuse
        self.asked: list[str] = []

    def confirm(self, line: str) -> bool:
        self.asked.append(f"confirm:{line}")
        return self._confirm

    def goal(self, default: str) -> str:
        self.asked.append("goal")
        return self._goal

    def text(self, question: str, default: str = "") -> str:
        self.asked.append(question.split(" ")[0])
        return self.texts.pop(0) if self.texts else default

    def reuse(self, run_name: str, line: str) -> bool:
        self.asked.append("reuse")
        return self._reuse


def test_flags_win_and_nothing_is_missing() -> None:
    res = resolve_context(
        ContextFlags(
            goal="compete",
            audience="freelance designers",
            competitors=["HoneyBook"],
            context="We make Flowdesk",
        )
    )
    assert res.missing == []
    assert res.context.goal == "compete"
    assert res.context.sources["goal"] == "flag"
    assert res.context.audience_types == ["freelancer"]


def test_brief_fields_need_confidence() -> None:
    res = resolve_context(
        ContextFlags(), brief("marketing", 0.9, "small agencies", CONFIDENT - 0.01)
    )
    assert res.context.goal == "marketing" and res.context.sources["goal"] == "brief"
    assert res.context.audience == ""  # below the threshold: asked, not assumed
    assert "audience" in res.missing
    assert res.short_topic == "client portal software"


def test_context_only_asked_when_goal_needs_a_product() -> None:
    assert "context" not in resolve_context(ContextFlags(goal="idea", audience="x")).missing
    assert resolve_context(ContextFlags(goal="improve", audience="x")).missing == ["context"]
    with_url = ContextFlags(goal="improve", audience="x", product_url="https://a.example")
    assert resolve_context(with_url).missing == []


def test_previous_run_fills_gaps_but_not_flags() -> None:
    prev = RunContext(goal="compete", audience="agencies", competitors=["Asana"])
    res = resolve_context(ContextFlags(goal="idea"), None, prev)
    assert res.context.goal == "idea"
    assert res.context.audience == "agencies" and res.context.sources["audience"] == "previous"


def test_non_interactive_defaults_are_recorded() -> None:
    ctx = apply_defaults(resolve_context(ContextFlags()))
    assert ctx.goal == "idea" and ctx.sources["goal"] == "default"
    assert any("assumed 'idea'" in a for a in ctx.assumptions)


def test_asks_at_most_three_and_adds_context_for_improve() -> None:
    res = resolve_context(ContextFlags())
    p = FakePrompter(goal="improve", texts=["freelance designers", "https://flowdesk.example"])
    ctx = ask_missing(res, p)
    assert p.asked == ["goal", "Who", "Your"]
    assert ctx.goal == "improve" and ctx.audience_types == ["freelancer"]
    assert ctx.product_url == "https://flowdesk.example"


def test_confirm_line_format() -> None:
    ctx = RunContext(goal="compete", audience="freelance designers", competitors=["HoneyBook"])
    assert (
        confirm_line(ctx) == "Goal: compete · Audience: freelance designers · Competitor: HoneyBook"
    )


def test_audience_types_and_products_for() -> None:
    assert audience_types("solo founders and small agencies") == ["freelancer", "agency", "startup"]
    ctx = RunContext(competitors=["HoneyBook"], product_name="Flowdesk")
    assert products_for(ctx, ["Dubsado", "honeybook"]) == ["Dubsado", "honeybook", "Flowdesk"]
    assert products_for(RunContext(), None) is None


async def test_onboard_reads_long_topic_as_brief() -> None:
    llm = OfflineLLM(products=PRODUCTS)
    topic = "I run Flowdesk, a project management tool for small agencies. Where are ClickUp and Asana failing people?"
    out = await onboard(topic, ContextFlags(), llm, "m")
    assert out.topic == "project management tool"
    c = out.context
    assert (c.goal, c.audience, c.product_name) == ("compete", "small agencies", "Flowdesk")
    assert c.competitors == ["ClickUp", "Asana"]


async def test_onboard_interactive_edit_reasks_everything() -> None:
    llm = OfflineLLM(products=PRODUCTS)
    p = FakePrompter(goal="marketing", texts=["developers"], confirm=False)
    out = await onboard(
        "x", ContextFlags(goal="compete", audience="agencies"), llm, "m", prompter=p
    )
    assert p.asked[0].startswith("confirm:Goal: compete")
    assert out.context.goal == "marketing" and out.context.audience == "developers"


@respx.mock
async def test_product_url_is_fetched_and_summarized() -> None:
    respx.get("https://flowdesk.example/").respond(
        text=(
            "<html><head><title>Flowdesk</title><meta name='description' content='Client portal for "
            "designers'></head><body><script>x()</script><h1>Client portal, time tracking and "
            "invoices</h1></body></html>"
        )
    )
    llm = OfflineLLM()
    out = await onboard(
        "client portals",
        ContextFlags(goal="improve", audience="designers", product_url="https://flowdesk.example/"),
        llm,
        "m",
    )
    assert out.context.product_name == "Flowdesk"
    assert "Client portal" in out.context.product_summary
    assert "time tracking" in out.context.product_features


@respx.mock
async def test_offline_never_fetches_the_url() -> None:
    route = respx.get("https://flowdesk.example/").respond(text="x")
    out = await onboard(
        "x",
        ContextFlags(
            goal="improve",
            audience="a",
            context="A client portal",
            product_url="https://flowdesk.example/",
        ),
        OfflineLLM(),
        "m",
        offline=True,
    )
    assert not route.called
    assert any("not fetched" in a for a in out.context.assumptions)
    assert out.context.product_summary == "A client portal"


@respx.mock
async def test_unreachable_url_becomes_an_assumption() -> None:
    respx.get("https://down.example/").mock(side_effect=httpx.ConnectError("boom"))
    out = await onboard(
        "x",
        ContextFlags(goal="improve", audience="a", product_url="https://down.example/"),
        OfflineLLM(),
        "m",
    )
    assert any("Could not read" in a for a in out.context.assumptions)


def test_page_text_strips_markup() -> None:
    t = page_text("<title>A &amp; B</title><style>p{}</style><p>Hello <b>world</b></p>")
    assert t == "A & B Hello world"


def test_cli_saves_context_without_asking(tmp_path: Path) -> None:
    out = tmp_path / "run"
    res = CliRunner().invoke(
        app,
        [
            "run",
            "project management tools",
            "--offline",
            "--threads",
            "30",
            "--out",
            str(out),
            "--goal",
            "compete",
            "--competitors",
            "ClickUp,Asana",
            "--audience",
            "agencies",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Goal: compete" in res.output
    ctx = load_run(out).meta.context
    assert ctx is not None and ctx.competitors == ["ClickUp", "Asana"]
    assert ctx.audience_types == ["agency"]


def test_cli_rejects_bad_goal() -> None:
    res = CliRunner().invoke(app, ["run", "x", "--offline", "--goal", "profit"])
    assert res.exit_code == 2


@pytest.mark.parametrize("old", [{}, {"context": None}])
def test_old_run_meta_still_loads(tmp_path: Path, old: dict[str, object]) -> None:
    import json

    from painminer.models import RunMeta

    data = {"version": "0.1.0", "topic": "t", "slug": "s", "created_at": "2026-01-01", **old}
    assert RunMeta.model_validate(json.loads(json.dumps(data))).context is None
