"""Stage 7: shape the finished themes around the user's goal and audience.

Everything countable is computed here from verified data: opportunity scores, praise vs.
complaint ratios, audience weighting, the language bank, persona groups, competitor shares and
switch flows. The strong model sees only theme summaries plus these numbers, and returns
judgments and wording keyed by theme id. Code then attaches the evidence (counts and quotes) to
every item, so nothing the model writes can carry an invented number or quote.

Outputs (in ``data/``): ``personalize.json`` (the goal section), ``opportunities.json``,
``language_bank.json``, ``personas.json`` and the 3-step action plan inside personalize.json.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from painminer import schemas
from painminer.analysis import theme_of
from painminer.llm import LLMClient, LLMRequest
from painminer.models import GOALS, Mention, Pain, RunContext, Theme
from painminer.prompts import load_prompt

AUDIENCE_WEIGHT = 1.5
SOLVE_VALUE = {"unsolved": 0.0, "partly": 0.5, "solved": 1.0, "gap": 0.0}
GOAL_TITLES = {
    "idea": "Find a product idea worth building",
    "improve": "Improve your product",
    "compete": "Beat your competitors",
    "marketing": "Market in your customers' words",
}
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'$%.-]*")
_STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "is",
    "are",
    "was",
    "it",
    "its",
    "this",
    "that",
    "i",
    "we",
    "you",
    "they",
    "my",
    "our",
    "me",
    "us",
    "so",
    "just",
    "be",
    "been",
    "have",
    "has",
    "had",
    "do",
    "does",
    "at",
    "as",
    "by",
    "from",
    "if",
    "than",
    "then",
    "there",
    "here",
    "what",
    "which",
    "who",
    "when",
    "all",
    "any",
    "can",
    "once",
    "every",
    "because",
    "like",
    "about",
    "into",
    "after",
    "before",
    "their",
    "them",
    "half",
    "one",
    "two",
    "too",
    "very",
    "really",
    "not",
    "no",
    "how",
    "why",
    "even",
    "still",
}


# ---------------------------------------------------------------------------
# pure computations
# ---------------------------------------------------------------------------


def _tokens(text: str) -> set[str]:
    return {w.lower().strip(".") for w in _WORD.findall(text)} - _STOP


def audience_weight(p: Pain, types: list[str]) -> float:
    return AUDIENCE_WEIGHT if types and p.user_type in types else 1.0


def assign_praise(
    praise: list[Mention], themes: list[Theme], pains_by_theme: dict[str, list[Pain]]
) -> dict[str, list[Mention]]:
    """Attach each praise sentence to the theme whose vocabulary it shares most.

    Praise is product-level in the data ("Linear is fast"), so it is matched to themes by word
    overlap with the theme's pains, and must mention a product the theme complains about.
    """
    vocab: dict[str, Counter[str]] = {}
    products: dict[str, set[str]] = {}
    for t in themes:
        c: Counter[str] = Counter()
        for p in pains_by_theme.get(t.id, []):
            c.update(_tokens(p.pain + " " + p.quote))
        vocab[t.id] = c
        products[t.id] = {name.lower() for name, _ in t.top_products}
    out: dict[str, list[Mention]] = defaultdict(list)
    for m in praise:
        words = _tokens(m.quote) - {m.product.lower()}
        best, best_score = "", 0.0
        for t in themes:
            total = sum(vocab[t.id].values()) or 1
            score = sum(vocab[t.id][w] for w in words) / math.sqrt(total)
            if m.product.lower() in products[t.id]:
                score *= 1.5
            if score > best_score:
                best, best_score = t.id, score
        if best and best_score > 0:
            out[best].append(m)
    return out


def opportunities(
    themes: list[Theme], pains: list[Pain], praise: list[Mention], ctx: RunContext
) -> list[dict[str, Any]]:
    """Per-theme opportunity rows: frequency, severity, solve estimate and audience weight."""
    tmap = theme_of(themes)
    by_theme: dict[str, list[Pain]] = defaultdict(list)
    for p in pains:
        if p.verified and p.id in tmap:
            by_theme[tmap[p.id]].append(p)
    praise_by = assign_praise(praise, themes, by_theme)
    total = sum(len(v) for v in by_theme.values()) or 1
    rows = []
    for t in themes:
        ps = by_theme.get(t.id, [])
        aud = sum(1 for p in ps if ctx.audience_types and p.user_type in ctx.audience_types)
        weighted = sum(audience_weight(p, ctx.audience_types) for p in ps)
        n_praise = len(praise_by.get(t.id, []))
        ratio = n_praise / (n_praise + len(ps)) if ps or n_praise else 0.0
        quote = t.top_quotes[0] if t.top_quotes else None
        rows.append(
            {
                "theme_id": t.id,
                "name": t.name,
                "summary": t.summary,
                "frequency": len(ps),
                "share": round(len(ps) / total, 4),
                "threads": t.unique_threads,
                "severity": round(t.severity_avg, 2),
                "audience_pains": aud,
                "weighted_frequency": round(weighted, 1),
                "wtp": t.wtp_count,
                "switching": t.switching_count,
                "products": [name for name, _ in t.top_products[:4]],
                "praise": n_praise,
                "praise_examples": [
                    {"quote": m.quote, "product": m.product, "link": m.permalink}
                    for m in praise_by.get(t.id, [])[:3]
                ],
                "praise_ratio": round(ratio, 3),
                "solve_level": "",  # filled after the model's judgment
                "solve_reason": "",
                "solve_score": round(ratio, 3),
                "solve_is_estimate": True,
                "top_quote": quote.model_dump() if quote else None,
            }
        )
    return rows


def finish_opportunities(rows: list[dict[str, Any]], solve: dict[str, dict[str, str]]) -> None:
    """Blend the praise ratio with the model's judgment, then score and rank."""
    for r in rows:
        judged = solve.get(r["theme_id"], {})
        level = judged.get("level") or (
            "solved"
            if r["praise_ratio"] >= 0.5
            else "partly"
            if r["praise_ratio"] >= 0.15
            else "unsolved"
        )
        r["solve_level"] = level
        r["solve_reason"] = judged.get("reason", "")
        r["solve_score"] = round(0.5 * r["praise_ratio"] + 0.5 * SOLVE_VALUE.get(level, 0.0), 3)
        signals = 1 + (r["wtp"] + r["switching"]) / max(1, r["frequency"])
        r["score"] = round(
            r["weighted_frequency"] * r["severity"] * (1 - 0.7 * r["solve_score"]) * signals, 1
        )
    rows.sort(key=lambda r: r["score"], reverse=True)
    for n, r in enumerate(rows, 1):
        r["rank"] = n


def _ngrams(words: list[str], n: int) -> list[tuple[int, int]]:
    return [(i, i + n) for i in range(len(words) - n + 1)]


def language_bank(
    themes: list[Theme], pains: list[Pain], per_theme: int = 8, min_count: int = 2
) -> list[dict[str, Any]]:
    """Recurring phrases customers use, per theme. Each phrase is a substring of a verified quote.

    Phrases are 2 to 6 word spans found in at least ``min_count`` different quotes. Shorter
    phrases that only occur inside a longer kept phrase with the same count are dropped.
    """
    tmap = theme_of(themes)
    quotes: dict[str, list[str]] = defaultdict(list)
    for p in pains:
        if p.verified and p.id in tmap:
            quotes[tmap[p.id]].append(p.quote)
    out = []
    for t in themes:
        counts: Counter[str] = Counter()
        surface: dict[str, str] = {}
        for q in dict.fromkeys(quotes.get(t.id, [])):
            spans = [(m.start(), m.end()) for m in _WORD.finditer(q)]
            seen: set[str] = set()
            for n in range(2, 6):
                for i, j in _ngrams([q[a:b] for a, b in spans], n):
                    phrase = q[spans[i][0] : spans[j - 1][1]].rstrip(".")
                    if re.search(r"[,;:.!?()]", phrase):
                        continue  # phrases never cross punctuation
                    words = phrase.lower().split()
                    if words[0] in _STOP or words[-1] in _STOP:
                        continue
                    if sum(w not in _STOP for w in words) < 2:
                        continue
                    key = phrase.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    counts[key] += 1
                    surface.setdefault(key, phrase)
        kept: list[tuple[str, int]] = []
        for key, c in sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]))):
            if c < min_count:
                break
            kw = set(key.split())
            if any(
                c == kc and (key in k or len(kw & set(k.split())) >= 0.5 * len(kw))
                for k, kc in kept
            ):
                continue  # a fragment of, or mostly the same words as, a phrase already kept
            kept.append((key, c))
            if len(kept) >= per_theme:
                break
        out.append(
            {
                "theme_id": t.id,
                "theme": t.name,
                "phrases": [{"phrase": surface[k], "count": c} for k, c in kept],
            }
        )
    return out


def persona_groups(
    themes: list[Theme], pains: list[Pain], ctx: RunContext, max_groups: int = 4
) -> list[dict[str, Any]]:
    """2 to 4 audience groups by user type, with counts, top themes, quotes and chart data."""
    tmap = theme_of(themes)
    names = {t.id: t.name for t in themes}
    groups: dict[str, list[Pain]] = defaultdict(list)
    for p in pains:
        if p.verified:
            groups[p.user_type].append(p)
    total = sum(len(v) for v in groups.values()) or 1
    floor = max(3, int(total * 0.02))
    ranked = sorted(
        ((ut, ps) for ut, ps in groups.items() if ut != "unknown"),
        key=lambda kv: (kv[0] not in ctx.audience_types, -len(kv[1])),
    )
    chosen = [(ut, ps) for ut, ps in ranked if len(ps) >= floor][:max_groups]
    if len(chosen) < 2 and "unknown" in groups:
        chosen.append(("unknown", groups["unknown"]))
    out = []
    for ut, ps in chosen[:max_groups]:
        worst = sorted(ps, key=lambda p: (p.severity, p.relevance), reverse=True)
        quotes, seen = [], set()
        for p in worst:
            if p.thread_id in seen:
                continue
            seen.add(p.thread_id)
            quotes.append(
                {
                    "quote": p.quote,
                    "link": p.permalink,
                    "severity": p.severity,
                    "theme": names.get(tmap.get(p.id, ""), ""),
                }
            )
            if len(quotes) >= 3:
                break
        theme_counts = Counter(tmap[p.id] for p in ps if p.id in tmap)
        out.append(
            {
                "user_type": ut,
                "in_audience": ut in ctx.audience_types,
                "count": len(ps),
                "share": round(len(ps) / total, 4),
                "top_themes": [
                    {"theme_id": tid, "name": names[tid], "count": c}
                    for tid, c in theme_counts.most_common(4)
                ],
                "categories": dict(Counter(p.category for p in ps).most_common()),
                "severity": dict(sorted(Counter(p.severity for p in ps).items())),
                "products": Counter(x for p in ps for x in p.products_mentioned).most_common(5),
                "wtp": sum(p.willingness_to_pay_signal for p in ps),
                "switching": sum(p.switching_signal for p in ps),
                "wishes": list(dict.fromkeys(p.wish for p in ps if p.wish))[:3],
                "quotes": quotes,
            }
        )
    return out


def competitor_stats(
    themes: list[Theme], pains: list[Pain], mentions: list[Mention], competitors: list[str]
) -> list[dict[str, Any]]:
    tmap = theme_of(themes)
    names = {t.id: t.name for t in themes}
    verified = [p for p in pains if p.verified]
    total = len(verified) or 1
    out = []
    for comp in competitors:
        low = comp.lower()
        ps = [p for p in verified if any(x.lower() == low for x in p.products_mentioned)]
        praise = sum(1 for m in mentions if m.kind == "praise" and m.product.lower() == low)
        left = [m for m in mentions if m.kind == "switch" and m.product.lower() == low]
        gained = [m for m in mentions if m.kind == "switch" and m.to_product.lower() == low]
        tc = Counter(tmap[p.id] for p in ps if p.id in tmap)
        worst = sorted(ps, key=lambda p: (p.severity, p.relevance), reverse=True)[:3]
        out.append(
            {
                "name": comp,
                "complaints": len(ps),
                "complaint_share": round(len(ps) / total, 4),
                "severity": round(sum(p.severity for p in ps) / len(ps), 2) if ps else 0.0,
                "praise": praise,
                "lost_to": Counter(m.to_product or "unnamed" for m in left).most_common(5),
                "gained_from": Counter(m.product or "unnamed" for m in gained).most_common(5),
                "weak_spots": [
                    {"theme_id": tid, "name": names[tid], "count": c}
                    for tid, c in tc.most_common(5)
                ],
                "quotes": [
                    {"quote": p.quote, "link": p.permalink, "severity": p.severity} for p in worst
                ],
            }
        )
    return out


def switch_flows(
    themes: list[Theme], pains: list[Pain], mentions: list[Mention], limit: int = 40
) -> list[dict[str, Any]]:
    """product -> reason -> destination flows. The reason is the theme of a pain in the same item."""
    tmap = theme_of(themes)
    names = {t.id: t.name for t in themes}
    reason_by_item: dict[str, str] = {}
    for p in sorted(pains, key=lambda p: p.severity, reverse=True):
        if p.verified and p.id in tmap and p.item_id not in reason_by_item:
            reason_by_item[p.item_id] = names[tmap[p.id]]
    flows: Counter[tuple[str, str, str, str]] = Counter()
    for m in mentions:
        if m.kind != "switch" or not m.product:
            continue
        flows[
            (
                m.product,
                reason_by_item.get(m.item_id, "Reason not stated"),
                m.to_product or "Unnamed alternative",
                m.status or "switched",
            )
        ] += 1
    return [
        {"from": f, "reason": r, "to": t, "status": s, "count": c}
        for (f, r, t, s), c in flows.most_common(limit)
    ]


def feature_fit(features: list[str], summary: str, theme: Theme) -> tuple[str, str]:
    """Offline fallback for "do you already solve this": word overlap with the product page."""
    if not features and not summary:
        return "gap", "No product information given."
    theme_words = _tokens(theme.name + " " + theme.summary + " " + theme.wish_summary)
    best, hit = 0.0, ""
    for f in [*features, summary]:
        fw = _tokens(f)
        if not fw:
            continue
        overlap = len(fw & theme_words) / len(fw)
        if overlap > best:
            best, hit = overlap, f
    if best >= 0.5:
        return "solved", f'Your product lists "{hit}".'
    if best >= 0.2:
        return "partly", f'Related: "{hit}".'
    return "gap", "Nothing on your product page addresses this."


# ---------------------------------------------------------------------------
# the model call and assembly
# ---------------------------------------------------------------------------


def build_request(
    topic: str,
    ctx: RunContext,
    opps: list[dict[str, Any]],
    groups: list[dict[str, Any]],
    comps: list[dict[str, Any]],
    model: str,
) -> LLMRequest:
    themes = [
        {
            k: r[k]
            for k in (
                "theme_id",
                "name",
                "summary",
                "frequency",
                "severity",
                "threads",
                "audience_pains",
                "wtp",
                "switching",
                "products",
                "praise",
                "praise_ratio",
            )
        }
        for r in opps
    ]
    payload = {
        "topic": topic,
        "goal": ctx.goal,
        "audience": ctx.audience,
        "product": {
            "name": ctx.product_name,
            "summary": ctx.product_summary,
            "features": ctx.product_features,
        },
        "competitors": ctx.competitors,
        "themes": themes,
        "top_themes": [
            r["theme_id"]
            for r in sorted(opps, key=lambda r: -r["weighted_frequency"] * r["severity"])[:5]
        ],
        "audience_groups": [
            {
                "user_type": g["user_type"],
                "count": g["count"],
                "themes": [t["name"] for t in g["top_themes"]],
            }
            for g in groups
        ],
        "competitor_weak_spots": [
            {
                "name": c["name"],
                "complaints": c["complaints"],
                "weak_spots": [w["theme_id"] for w in c["weak_spots"]],
            }
            for c in comps
        ],
    }
    return LLMRequest(
        stage="personalize",
        task="personalize",
        model=model,
        system=load_prompt("personalize").text,
        user=json.dumps(payload, indent=1, ensure_ascii=False),
        schema=schemas.PERSONALIZE,
        max_tokens=8_000,
        effort="medium",
        expected_output_tokens=3_000,
        payload=payload,
    )


def _ids(items: list[dict[str, Any]], valid: set[str]) -> list[dict[str, Any]]:
    return [i for i in items if i.get("theme_id") in valid]


def _evidence(theme_ids: list[str], opp_by: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [opp_by[t] for t in theme_ids if t in opp_by]
    q = next((r["top_quote"] for r in rows if r["top_quote"]), None)
    return {
        "theme_ids": [r["theme_id"] for r in rows],
        "themes": [r["name"] for r in rows],
        "mentions": sum(r["frequency"] for r in rows),
        "threads": sum(r["threads"] for r in rows),
        "quote": q,
    }


def assemble(
    ctx: RunContext,
    data: dict[str, Any],
    opps: list[dict[str, Any]],
    groups: list[dict[str, Any]],
    comps: list[dict[str, Any]],
    flows: list[dict[str, Any]],
    bank: list[dict[str, Any]],
    themes: list[Theme],
) -> dict[str, Any]:
    valid = {r["theme_id"] for r in opps}
    opp_by = {r["theme_id"]: r for r in opps}
    by_theme = {t.id: t for t in themes}
    solve = {s["theme_id"]: s for s in _ids(data.get("solve", []), valid)}
    finish_opportunities(opps, solve)

    persona_text = {p.get("user_type"): p for p in data.get("personas", [])}
    personas = []
    for g in groups:
        txt = persona_text.get(g["user_type"], {})
        personas.append(
            {
                **g,
                "name": txt.get("name") or f"The {g['user_type']}",
                "description": txt.get("description", ""),
                "goals": [str(x) for x in txt.get("goals", [])][:3],
            }
        )

    plan = []
    for step in data.get("action_plan", [])[:3]:
        ids = [t for t in step.get("theme_ids", []) if t in valid]
        if ids:
            plan.append({"step": step.get("step", ""), "proof": _evidence(ids, opp_by)})

    section: dict[str, Any] = {"goal": ctx.goal, "title": GOAL_TITLES[ctx.goal]}
    if ctx.goal == "idea":
        build = {b["theme_id"]: b["suggestion"] for b in _ids(data.get("build_first", []), valid)}
        top = []
        for r in opps[:5]:
            who = [
                g["user_type"]
                for g in groups
                if any(t["theme_id"] == r["theme_id"] for t in g["top_themes"])
            ]
            top.append(
                {
                    **r,
                    "who": who or [ctx.audience or "all users"],
                    "build_first": by_theme[r["theme_id"]].build_first
                    or build.get(r["theme_id"], ""),
                    "wish": by_theme[r["theme_id"]].wish_summary,
                }
            )
        section["opportunities"] = top
    elif ctx.goal == "improve":
        fit = {f["theme_id"]: f for f in _ids(data.get("fit", []), valid)}
        rows = []
        for r in opps:
            f = fit.get(r["theme_id"])
            if f is None:
                status, note = feature_fit(
                    ctx.product_features, ctx.product_summary, by_theme[r["theme_id"]]
                )
            else:
                status, note = f["status"], f.get("note", "")
            label = {"solved": "You already solve this", "partly": "Partly", "gap": "Gap"}[status]
            rows.append(
                {
                    **r,
                    "fit": status,
                    "fit_label": label,
                    "fit_note": note,
                    "wish": by_theme[r["theme_id"]].wish_summary,
                }
            )
        rows.sort(key=lambda r: ({"gap": 0, "partly": 1, "solved": 2}[r["fit"]], -r["score"]))
        section["requests"] = rows
        section["has_product_info"] = bool(ctx.product_summary or ctx.product_features)
    elif ctx.goal == "compete":
        pos = {p["theme_id"]: p["angle"] for p in _ids(data.get("positioning", []), valid)}
        section["competitors"] = comps
        section["switching"] = flows
        section["positioning"] = [
            {"angle": a, **_evidence([tid], opp_by)} for tid, a in pos.items()
        ]
    elif ctx.goal == "marketing":
        phrases = sorted(
            (dict(p, theme=b["theme"], theme_id=b["theme_id"]) for b in bank for p in b["phrases"]),
            key=lambda p: -p["count"],
        )
        section["headlines"] = phrases[:12]
        section["hooks"] = [
            {"text": h["text"], **_evidence([h["theme_id"]], opp_by)}
            for h in _ids(data.get("hooks", []), valid)
        ]
        section["objections"] = [
            {"text": o["text"], **_evidence([o["theme_id"]], opp_by)}
            for o in _ids(data.get("objections", []), valid)
        ]
        section["post_ideas"] = [
            {"format": i.get("format", ""), "text": i["text"], **_evidence([i["theme_id"]], opp_by)}
            for i in _ids(data.get("post_ideas", []), valid)
        ][:20]
    return {
        "context": ctx.model_dump(mode="json"),
        "section": section,
        "action_plan": plan,
        "personas": personas,
        "competitors": comps,
        "switching": flows,
        "audience_filter": {
            "types": ctx.audience_types,
            "pains": sum(r["audience_pains"] for r in opps),
            "total": sum(r["frequency"] for r in opps),
            "weight": AUDIENCE_WEIGHT,
        },
    }


async def personalize(
    topic: str,
    ctx: RunContext | None,
    themes: list[Theme],
    pains: list[Pain],
    mentions: list[Mention],
    llm: LLMClient,
    model: str,
) -> dict[str, Any]:
    from painminer.llm_offline import OfflineLLM

    ctx = ctx or RunContext()
    if ctx.goal not in GOALS:
        ctx.goal = "idea"
    praise = [m for m in mentions if m.kind == "praise"]
    opps = opportunities(themes, pains, praise, ctx)
    groups = persona_groups(themes, pains, ctx)
    comps = competitor_stats(themes, pains, mentions, ctx.competitors)
    flows = switch_flows(themes, pains, mentions)
    bank = language_bank(themes, pains)
    req = build_request(topic, ctx, opps, groups, comps, model)
    res = await llm.run_one(req)
    data = res.data if res.ok and res.data else (await OfflineLLM().call(req))[0]
    out = assemble(ctx, data, opps, groups, comps, flows, bank, themes)
    out["opportunities"] = opps
    out["language_bank"] = bank
    # Offline runs use templates by design; only a failed live call counts as a fallback.
    out["fallback"] = not (res.ok and res.data) and not isinstance(llm, OfflineLLM)
    return out
