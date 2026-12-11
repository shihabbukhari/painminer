from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from painminer.cache import Cache
from painminer.cost import CostTracker
from painminer.llm import AnthropicLLM, LLMRequest, _request_params


def message(data: Any, stop: str = "end_turn", cache_read: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop,
        content=[
            SimpleNamespace(
                type="text", text=json.dumps(data) if not isinstance(data, str) else data
            )
        ],
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=200,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=cache_read,
        ),
    )


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []
        self.batches = FakeBatches(self)

    async def create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeBatches:
    def __init__(self, parent: FakeMessages) -> None:
        self.parent = parent
        self.requests: list[dict[str, Any]] = []
        self.polls = 0

    async def create(self, requests: list[dict[str, Any]]) -> Any:
        self.requests = requests
        return SimpleNamespace(id="b1")

    async def retrieve(self, _id: str) -> Any:
        self.polls += 1
        return SimpleNamespace(processing_status="ended" if self.polls > 1 else "in_progress")

    async def results(self, _id: str) -> Any:
        reqs = self.requests

        async def gen() -> Any:
            for i, r in enumerate(reqs):
                if i == 0:
                    yield SimpleNamespace(
                        custom_id=r["custom_id"], result=SimpleNamespace(type="errored")
                    )
                else:
                    yield SimpleNamespace(
                        custom_id=r["custom_id"],
                        result=SimpleNamespace(type="succeeded", message=message({"ok": i})),
                    )

        return gen()


def client(responses: list[Any]) -> SimpleNamespace:
    return SimpleNamespace(messages=FakeMessages(responses))


def req(model: str = "claude-haiku-5-5", validate: Any = None, cid: str = "") -> LLMRequest:
    return LLMRequest(
        stage="filter",
        task="filter",
        model=model,
        system="SYSTEM",
        user="USER",
        schema={"type": "object"},
        max_tokens=500,
        validate=validate,
        custom_id=cid,
    )


def test_request_params_shape() -> None:
    p = _request_params(req())
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["output_config"]["format"] == {"type": "json_schema", "schema": {"type": "object"}}
    assert p["thinking"] == {"type": "disabled"}
    assert p["output_config"]["effort"] == "low"
    assert "temperature" not in p and "tool_choice" not in p
    strong = _request_params(req("claude-sonnet-5-5"))
    assert "thinking" not in strong


async def test_call_records_cost_and_caches(tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = client([message({"a": 1}, cache_read=500)])
    tracker = CostTracker(10)
    llm = AnthropicLLM("k", tracker, Cache(tmp_path / "c.db"), client=c)
    r1 = await llm.run_one(req())
    assert r1.ok and r1.data == {"a": 1}
    u = tracker.usage["filter"]
    assert (u.calls, u.input_tokens, u.output_tokens, u.cache_read_tokens) == (1, 1000, 200, 500)
    assert u.cost_usd > 0
    r2 = await llm.run_one(req())  # served from cache: no API call, no cost
    assert r2.cached and r2.data == {"a": 1}
    assert len(c.messages.calls) == 1
    assert tracker.usage["filter"].cached_calls == 1


async def test_validation_retry_then_success() -> None:
    def must_have_b(d: dict[str, Any]) -> None:
        if "b" not in d:
            raise ValueError("missing b")

    c = client([message({"a": 1}), message({"b": 2})])
    llm = AnthropicLLM("k", CostTracker(10), None, client=c)
    r = await llm.run_one(req(validate=must_have_b))
    assert r.ok and r.data == {"b": 2}
    assert "failed validation" in c.messages.calls[1]["messages"][0]["content"]


async def test_invalid_json_and_refusal() -> None:
    c = client([message("not json"), message("{bad"), message("[]")])
    r = await AnthropicLLM("k", CostTracker(10), None, client=c).run_one(req())
    assert not r.ok and "JSON" in (r.error or "")
    c2 = client([message({}, stop="refusal")])
    r2 = await AnthropicLLM("k", CostTracker(10), None, client=c2).run_one(req())
    assert not r2.ok and (r2.error or "").startswith("refusal")


async def test_budget_stops_new_requests() -> None:
    c = client([message({"a": 1}) for _ in range(5)])
    tracker = CostTracker(budget_usd=0.0)
    llm = AnthropicLLM("k", tracker, None, client=c)
    res = await llm.run_many([req(), req()])
    assert all(not r.ok for r in res)
    assert llm.budget_hit
    assert c.messages.calls == []


async def test_batch_mode_retries_failed_entries() -> None:
    c = client([message({"retried": True})])
    llm = AnthropicLLM("k", CostTracker(10), None, batch=True, client=c, poll_seconds=0)
    res = await llm.run_many([req(cid="a"), req(cid="b")])
    assert [r.data for r in res] == [{"retried": True}, {"ok": 1}]
    assert len(c.messages.batches.requests) == 2
    assert llm.tracker.usage["filter"].cost_usd > 0


@pytest.mark.parametrize("stop", ["max_tokens"])
async def test_truncated_output_is_an_error(stop: str) -> None:
    c = client([message({"a": 1}, stop=stop) for _ in range(3)])
    r = await AnthropicLLM("k", CostTracker(10), None, client=c).run_one(req())
    assert not r.ok and "max_tokens" in (r.error or "")


async def test_concurrent_requests_cannot_overspend() -> None:
    import asyncio

    from painminer.llm import LLMClient, Usage

    class SlowLLM(LLMClient):
        name = "slow"
        use_cache = False
        calls = 0

        async def call(self, r: LLMRequest) -> tuple[dict[str, Any], Usage]:
            self.calls += 1
            await asyncio.sleep(0.01)  # every worker is in flight before any is billed
            return {}, Usage(input_tokens=100_000, output_tokens=0)

    one = req().projected_cost()
    tracker = CostTracker(budget_usd=one * 2.5)
    llm = SlowLLM(tracker, concurrency=8)
    res = await llm.run_many([req() for _ in range(8)])
    assert llm.calls == 2
    assert sum(r.ok for r in res) == 2
    assert llm.budget_hit
