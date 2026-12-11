"""Stage 4: extract structured pain points with the cheap model, then verify every quote."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from painminer import schemas
from painminer.llm import LLMClient, LLMRequest
from painminer.models import Item, Mention, Pain, PainPoint
from painminer.pipeline.verify import VerifyReport, verify_quote
from painminer.prompts import load_prompt
from painminer.textutil import truncate

log = logging.getLogger(__name__)

BATCH_SIZE = 12
MAX_ITEM_CHARS = 3_000


@dataclass
class ExtractResult:
    pains: list[Pain] = field(default_factory=list)  # verified (plus flagged, if kept)
    report: VerifyReport = field(default_factory=VerifyReport)
    invalid_pains: int = 0  # schema-invalid entries dropped
    unprocessed: list[str] = field(default_factory=list)
    dropped_examples: list[dict[str, str]] = field(default_factory=list)
    mentions: list[Mention] = field(default_factory=list)  # verified praise and switches
    mentions_dropped: int = 0


def pain_id(item_id: str, quote: str) -> str:
    return hashlib.sha1(f"{item_id}|{quote}".encode()).hexdigest()[:12]


def _render(local_id: str, item: Item) -> str:
    kind = "post" if item.kind == "post" else "comment"
    return f"### {local_id} [{kind} in {item.display_community}]\n{truncate(item.text, MAX_ITEM_CHARS)}"


def _validate(data: dict[str, Any]) -> None:
    if not isinstance(data.get("items"), list):
        raise ValueError("missing 'items' list")


def build_requests(
    topic: str, items: list[Item], model: str, products: list[str], batch_size: int = BATCH_SIZE
) -> list[tuple[LLMRequest, dict[str, Item]]]:
    system = load_prompt("extract").text
    prod_line = ", ".join(products[:30]) if products else "(none given)"
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        id_map = {f"i{n}": it for n, it in enumerate(chunk)}
        body = "\n\n".join(_render(lid, it) for lid, it in id_map.items())
        req = LLMRequest(
            stage="extract",
            task="extract",
            model=model,
            system=system,
            user=(
                f"Research topic: {topic}\nProducts known in this space: {prod_line}\n\n"
                f"Items ({len(chunk)}):\n\n{body}"
            ),
            schema=schemas.EXTRACT,
            max_tokens=max(2_000, 400 * len(chunk)),
            expected_output_tokens=150 * len(chunk),
            payload={
                "topic": topic,
                "products": products,
                "items": [
                    {
                        "id": lid,
                        "item_id": it.id,
                        "text": it.text,
                        "title": it.title if it.kind == "post" else "",
                    }
                    for lid, it in id_map.items()
                ],
            },
            validate=_validate,
            custom_id=f"extract-{start}",
        )
        out.append((req, id_map))
    return out


async def extract_pains(
    topic: str,
    items: list[Item],
    llm: LLMClient,
    model: str,
    products: list[str] | None = None,
    relevance: dict[str, float] | None = None,
    keep_unverified: bool = False,
    batch_size: int = BATCH_SIZE,
    on_progress: Callable[[int], None] | None = None,
) -> ExtractResult:
    built = build_requests(topic, items, model, products or [], batch_size)
    results = await llm.run_many([r for r, _ in built], on_done=on_progress)
    out = ExtractResult()
    seen: set[str] = set()
    for (_req, id_map), res in zip(built, results, strict=True):
        if not res.ok or res.data is None:
            out.unprocessed.extend(it.id for it in id_map.values())
            continue
        for entry in res.data.get("items", []):
            item = id_map.get(str(entry.get("id")))
            if item is None:
                continue
            _collect_mentions(entry, item, out, seen)
            for raw in entry.get("pains", []) or []:
                try:
                    pp = PainPoint.model_validate(_coerce(raw))
                except ValidationError:
                    out.invalid_pains += 1
                    continue
                ok = verify_quote(pp.quote, item.text)
                out.report.total += 1
                if ok:
                    out.report.verified += 1
                elif len(out.dropped_examples) < 50:
                    out.dropped_examples.append({"item_id": item.id, "quote": pp.quote})
                if not ok and not keep_unverified:
                    continue
                pid = pain_id(item.id, pp.quote)
                if pid in seen:
                    continue
                seen.add(pid)
                out.pains.append(
                    Pain(
                        **pp.model_dump(),
                        id=pid,
                        item_id=item.id,
                        thread_id=item.thread_id,
                        source=item.source,
                        community=item.community,
                        permalink=item.permalink,
                        created_utc=item.created_utc,
                        item_score=item.score,
                        relevance=(relevance or {}).get(item.id, 1.0),
                        verified=ok,
                    )
                )
    return out


def _collect_mentions(
    entry: dict[str, Any], item: Item, out: ExtractResult, seen: set[str]
) -> None:
    """Keep praise and switch sentences whose quote is verbatim in the item."""
    raws: list[tuple[str, dict[str, Any]]] = [
        ("praise", r) for r in entry.get("praise") or [] if isinstance(r, dict)
    ] + [("switch", r) for r in entry.get("switches") or [] if isinstance(r, dict)]
    for kind, raw in raws:
        quote = str(raw.get("quote") or "")
        product = str(raw.get("product") or raw.get("from_product") or "").strip()
        to_product = str(raw.get("to_product") or "").strip()
        if not quote or (kind == "praise" and not product):
            continue
        if not verify_quote(quote, item.text):
            out.mentions_dropped += 1
            continue
        key = pain_id(item.id, f"{kind}:{quote}")
        if key in seen:
            continue
        seen.add(key)
        status = str(raw.get("status") or "switched") if kind == "switch" else ""
        out.mentions.append(
            Mention(
                kind=kind,
                quote=quote,
                product=product,
                to_product=to_product,
                status=status if status in ("switched", "considering", "") else "switched",
                item_id=item.id,
                thread_id=item.thread_id,
                source=item.source,
                community=item.community,
                permalink=item.permalink,
                created_utc=item.created_utc,
            )
        )


def _coerce(raw: Any) -> Any:
    """Clamp severity into range; everything else is validated strictly."""
    if isinstance(raw, dict) and isinstance(raw.get("severity"), int | float):
        raw = {**raw, "severity": int(min(5, max(1, round(raw["severity"]))))}
    return raw
