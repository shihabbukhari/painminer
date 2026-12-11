"""The LLM layer: one interface, a real Anthropic client and shared caching/budget logic.

Every stage builds a list of :class:`LLMRequest` and calls :meth:`LLMClient.run_many`. The base
class handles the response cache, budget enforcement, validation retries and cost accounting,
so the real client and the offline client only implement a single call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from painminer.cache import Cache
from painminer.cost import BudgetExceededError, CostTracker, cost_of
from painminer.textutil import approx_tokens

log = logging.getLogger(__name__)

MAX_VALIDATION_RETRIES = 2


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


@dataclass
class LLMRequest:
    """One structured-output request."""

    stage: str  # cost bucket: discover | filter | extract | cluster | synthesize | ask
    task: str  # prompt name, also tells the offline client what to do
    model: str
    system: str
    user: str
    schema: dict[str, Any]
    max_tokens: int = 4_000
    effort: str = "low"
    expected_output_tokens: int = 0  # for the budget pre-check; 0 means max_tokens / 4
    payload: dict[str, Any] = field(default_factory=dict)  # structured input for offline mode
    validate: Callable[[dict[str, Any]], Any] | None = None
    custom_id: str = ""

    def cache_key(self) -> str:
        blob = json.dumps(
            [self.model, self.task, self.system, self.user, self.schema], sort_keys=True
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def projected_cost(self) -> float:
        out = self.expected_output_tokens or self.max_tokens // 4
        return cost_of(self.model, approx_tokens(self.system + self.user), out)


@dataclass
class LLMResult:
    request: LLMRequest
    data: dict[str, Any] | None = None
    error: str | None = None
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.data is not None and self.error is None


class LLMError(RuntimeError):
    pass


class RefusalError(LLMError):
    pass


class LLMClient(ABC):
    """Shared caching, budget and retry logic around a single structured call."""

    name = "base"
    use_cache = True

    def __init__(
        self,
        tracker: CostTracker,
        cache: Cache | None = None,
        concurrency: int = 8,
        batch: bool = False,
    ) -> None:
        self.tracker = tracker
        self.cache = cache
        self.concurrency = concurrency
        self.batch = batch
        self.budget_hit = False

    @abstractmethod
    async def call(self, req: LLMRequest) -> tuple[dict[str, Any], Usage]:
        """Make one request and return parsed JSON plus token usage."""

    async def call_batch(self, reqs: list[LLMRequest]) -> list[LLMResult]:
        """Submit many requests at once. Default: plain concurrent calls."""
        return await self._run_concurrent(reqs, None)

    # ------------------------------------------------------------------
    async def run_many(
        self,
        reqs: list[LLMRequest],
        on_done: Callable[[int], None] | None = None,
    ) -> list[LLMResult]:
        """Run requests, reusing cached responses, respecting the budget. Order is preserved."""
        results: list[LLMResult | None] = [None] * len(reqs)
        pending: list[tuple[int, LLMRequest]] = []
        for i, r in enumerate(reqs):
            hit = self._cached(r)
            if hit is not None:
                results[i] = hit
                if on_done:
                    on_done(1)
            else:
                pending.append((i, r))

        if pending:
            todo = [r for _, r in pending]
            if self.batch and len(todo) > 1:
                fresh = await self.call_batch(todo)
                if on_done:
                    on_done(len(fresh))
            else:
                fresh = await self._run_concurrent(todo, on_done)
            for (i, _), res in zip(pending, fresh, strict=True):
                results[i] = res
        return [
            r if r is not None else LLMResult(reqs[i], error="missing")
            for i, r in enumerate(results)
        ]

    async def run_one(self, req: LLMRequest) -> LLMResult:
        return (await self.run_many([req]))[0]

    # ------------------------------------------------------------------
    def _cached(self, req: LLMRequest) -> LLMResult | None:
        if not (self.use_cache and self.cache):
            return None
        hit = self.cache.get_llm(req.cache_key())
        if hit is None:
            return None
        data = hit.get("data")
        if not isinstance(data, dict):
            return None
        if req.validate is not None:
            try:
                req.validate(data)
            except Exception:
                return None
        self.tracker.record(req.stage, req.model, 0, 0, cached=True)
        return LLMResult(req, data=data, cached=True)

    def _store(self, req: LLMRequest, data: dict[str, Any]) -> None:
        if self.use_cache and self.cache:
            self.cache.put_llm(req.cache_key(), req.model, {"data": data})

    def _account(self, req: LLMRequest, usage: Usage, batch: bool = False) -> None:
        self.tracker.record(
            req.stage,
            req.model,
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_write_tokens,
            usage.cache_read_tokens,
            batch=batch,
        )

    async def _run_concurrent(
        self, reqs: list[LLMRequest], on_done: Callable[[int], None] | None
    ) -> list[LLMResult]:
        sem = asyncio.Semaphore(self.concurrency)

        async def worker(req: LLMRequest) -> LLMResult:
            async with sem:
                res = await self._call_validated(req)
            if on_done:
                on_done(1)
            return res

        return list(await asyncio.gather(*(worker(r) for r in reqs)))

    async def _call_validated(self, req: LLMRequest) -> LLMResult:
        if self.budget_hit:
            return LLMResult(req, error="budget")
        last_error = ""
        attempt_req = req
        for _attempt in range(MAX_VALIDATION_RETRIES + 1):
            hold = attempt_req.projected_cost()
            try:
                self.tracker.reserve(hold)
            except BudgetExceededError as exc:
                self.budget_hit = True
                return LLMResult(req, error=f"budget: {exc}")
            try:
                data, usage = await self.call(attempt_req)
            except RefusalError as exc:
                return LLMResult(req, error=f"refusal: {exc}")
            except LLMError as exc:
                last_error = str(exc)
                continue
            finally:
                self.tracker.release(hold)
            self._account(attempt_req, usage)
            try:
                if req.validate is not None:
                    req.validate(data)
            except Exception as exc:
                last_error = f"invalid output: {exc}"
                attempt_req = _with_retry_note(req, last_error)
                continue
            self._store(req, data)
            return LLMResult(req, data=data)
        log.warning("LLM request %s/%s failed: %s", req.stage, req.task, last_error)
        return LLMResult(req, error=last_error or "failed")


def _with_retry_note(req: LLMRequest, error: str) -> LLMRequest:
    note = (
        "\n\nYour previous answer failed validation with this error: "
        f"{error[:500]}\nReturn corrected JSON that follows the schema exactly."
    )
    return LLMRequest(
        stage=req.stage,
        task=req.task,
        model=req.model,
        system=req.system,
        user=req.user + note,
        schema=req.schema,
        max_tokens=req.max_tokens,
        effort=req.effort,
        expected_output_tokens=req.expected_output_tokens,
        payload=req.payload,
        validate=req.validate,
        custom_id=req.custom_id,
    )


# ---------------------------------------------------------------------------
# Real Anthropic client
# ---------------------------------------------------------------------------


def _request_params(req: LLMRequest) -> dict[str, Any]:
    """Build Messages API params for a structured-output request.

    - The stable system prompt carries a cache breakpoint, so batches of the same stage share a
      cached prefix (it only caches once the prefix passes the model's minimum length, which is
      why the system prompts include worked examples).
    - Output is constrained with ``output_config.format`` (forced tool choice is not available on
      current models), then validated with Pydantic by the caller.
    - Haiku runs with thinking disabled at low effort: bulk filter/extract calls don't need it and
      thinking tokens are billed as output.
    """
    params: dict[str, Any] = {
        "model": req.model,
        "max_tokens": req.max_tokens,
        "system": [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": req.user}],
        "output_config": {
            "format": {"type": "json_schema", "schema": req.schema},
            "effort": req.effort,
        },
    }
    if "haiku" in req.model:
        params["thinking"] = {"type": "disabled"}
        params["output_config"]["effort"] = "low"
    return params


def _parse_message(message: Any) -> tuple[dict[str, Any], Usage]:
    stop = getattr(message, "stop_reason", None)
    if stop == "refusal":
        raise RefusalError("model declined the request")
    if stop == "max_tokens":
        raise LLMError("response hit max_tokens before the JSON was complete")
    text = "".join(b.text for b in message.content if getattr(b, "type", "") == "text")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"response was not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("response JSON was not an object")
    u = message.usage
    usage = Usage(
        input_tokens=int(getattr(u, "input_tokens", 0) or 0),
        output_tokens=int(getattr(u, "output_tokens", 0) or 0),
        cache_write_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
        cache_read_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
    )
    return data, usage


class AnthropicLLM(LLMClient):
    """Calls the Anthropic Messages API with the user's own key."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        tracker: CostTracker,
        cache: Cache | None = None,
        concurrency: int = 8,
        batch: bool = False,
        client: Any = None,
        poll_seconds: float = 30.0,
    ) -> None:
        super().__init__(tracker, cache, concurrency, batch)
        if client is None:
            import anthropic

            # The SDK retries 429/5xx/connection errors with exponential backoff.
            client = anthropic.AsyncAnthropic(api_key=api_key or None, max_retries=6)
        self.client = client
        self.poll_seconds = poll_seconds

    async def call(self, req: LLMRequest) -> tuple[dict[str, Any], Usage]:
        import anthropic

        try:
            message = await self.client.messages.create(**_request_params(req))
        except anthropic.BadRequestError as exc:
            raise LLMError(f"bad request: {exc.message}") from exc
        except anthropic.AuthenticationError as exc:
            raise SystemExit(
                "Anthropic rejected the API key. Run `painminer init` or set ANTHROPIC_API_KEY."
            ) from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"connection error: {exc}") from exc
        return _parse_message(message)

    async def call_batch(self, reqs: list[LLMRequest]) -> list[LLMResult]:
        """Use the Message Batches API (50% cheaper, asynchronous)."""
        try:
            self.tracker.check(sum(r.projected_cost() for r in reqs) * 0.5)
        except BudgetExceededError:
            # Too big for one batch under the budget: fall back to incremental calls, which
            # stop cleanly at the budget.
            return await self._run_concurrent(reqs, None)

        by_id: dict[str, LLMRequest] = {}
        requests = []
        for i, r in enumerate(reqs):
            cid = r.custom_id or f"r{i}"
            cid = f"{cid[:50]}-{i}"
            by_id[cid] = r
            requests.append({"custom_id": cid, "params": _request_params(r)})

        batch = await self.client.messages.batches.create(requests=requests)
        while True:
            status = await self.client.messages.batches.retrieve(batch.id)
            if status.processing_status == "ended":
                break
            await asyncio.sleep(self.poll_seconds)

        out: dict[str, LLMResult] = {}
        retry: list[LLMRequest] = []
        results = await self.client.messages.batches.results(batch.id)
        async for entry in results:
            req = by_id.get(entry.custom_id)
            if req is None:
                continue
            if entry.result.type != "succeeded":
                retry.append(req)
                continue
            try:
                data, usage = _parse_message(entry.result.message)
                self._account(req, usage, batch=True)
                if req.validate is not None:
                    req.validate(data)
            except RefusalError as exc:
                out[entry.custom_id] = LLMResult(req, error=f"refusal: {exc}")
                continue
            except Exception:
                retry.append(req)
                continue
            self._store(req, data)
            out[entry.custom_id] = LLMResult(req, data=data)

        retried = await self._run_concurrent(retry, None) if retry else []
        retried_by_req = {id(r.request): r for r in retried}
        final: list[LLMResult] = []
        for cid, req in by_id.items():
            if cid in out:
                final.append(out[cid])
            else:
                final.append(retried_by_req.get(id(req), LLMResult(req, error="batch failed")))
        return final
