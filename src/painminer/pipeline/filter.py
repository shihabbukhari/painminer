"""Stage 3: drop irrelevant items with the cheap model, many items per request."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from painminer import schemas
from painminer.llm import LLMClient, LLMRequest
from painminer.models import FilterDecision, Item
from painminer.prompts import load_prompt
from painminer.textutil import truncate

BATCH_SIZE = 40
MAX_ITEM_CHARS = 1_200
THRESHOLD = 0.5


@dataclass
class FilterResult:
    decisions: dict[str, FilterDecision] = field(default_factory=dict)
    unprocessed: list[str] = field(default_factory=list)  # item ids skipped (budget or errors)

    def relevant_ids(self, threshold: float = THRESHOLD) -> list[str]:
        return [i for i, d in self.decisions.items() if d.relevant and d.relevance >= threshold]


def _render_item(local_id: str, item: Item) -> str:
    if item.kind == "post":
        head = f"### {local_id} [post in {item.display_community}]"
    else:
        head = f'### {local_id} [comment on "{truncate(item.title, 120)}"]'
    return f"{head}\n{truncate(item.text, MAX_ITEM_CHARS)}"


def build_requests(
    topic: str, items: list[Item], model: str, batch_size: int = BATCH_SIZE
) -> list[tuple[LLMRequest, dict[str, str]]]:
    system = load_prompt("filter").text
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        id_map = {f"i{n}": it.id for n, it in enumerate(chunk)}
        body = "\n\n".join(_render_item(f"i{n}", it) for n, it in enumerate(chunk))
        expected = set(id_map)

        def validate(data: dict[str, Any], expected: set[str] = expected) -> None:
            got = {d["id"] for d in data.get("decisions", [])}
            missing = expected - got
            if len(missing) > max(1, len(expected) // 10):
                raise ValueError(f"missing decisions for {sorted(missing)[:5]}")
            for d in data["decisions"]:
                FilterDecision.model_validate(
                    {**d, "relevance": min(1.0, max(0.0, d["relevance"]))}
                )

        req = LLMRequest(
            stage="filter",
            task="filter",
            model=model,
            system=system,
            user=f"Research topic: {topic}\n\nItems ({len(chunk)}):\n\n{body}",
            schema=schemas.FILTER,
            max_tokens=max(1_000, 60 * len(chunk)),
            expected_output_tokens=20 * len(chunk),
            payload={
                "topic": topic,
                "items": [
                    {"id": lid, "text": it.text, "kind": it.kind}
                    for lid, it in zip(id_map, chunk, strict=True)
                ],
            },
            validate=validate,
            custom_id=f"filter-{start}",
        )
        out.append((req, id_map))
    return out


async def filter_items(
    topic: str,
    items: list[Item],
    llm: LLMClient,
    model: str,
    batch_size: int = BATCH_SIZE,
    on_progress: Callable[[int], None] | None = None,
) -> FilterResult:
    built = build_requests(topic, items, model, batch_size)
    results = await llm.run_many([r for r, _ in built], on_done=on_progress)
    out = FilterResult()
    for (_req, id_map), res in zip(built, results, strict=True):
        if not res.ok or res.data is None:
            out.unprocessed.extend(id_map.values())
            continue
        seen = set()
        for d in res.data.get("decisions", []):
            real = id_map.get(str(d.get("id")))
            if real is None:
                continue
            seen.add(real)
            out.decisions[real] = FilterDecision(
                id=real,
                relevant=bool(d.get("relevant")),
                relevance=min(1.0, max(0.0, float(d.get("relevance", 0)))),
                reason=str(d.get("reason", ""))[:200],
            )
        # Items the model skipped: keep them rather than silently losing evidence.
        for real in id_map.values():
            if real not in seen:
                out.decisions[real] = FilterDecision(
                    id=real, relevant=True, relevance=THRESHOLD, reason="not scored; kept"
                )
    return out
