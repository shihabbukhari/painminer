"""Stage 5: embed pain sentences, cluster them, and have the strong model name the themes."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from numpy.typing import NDArray

from painminer import schemas
from painminer.embed import Embedder
from painminer.llm import LLMClient, LLMRequest
from painminer.llm_offline import OfflineLLM
from painminer.models import CATEGORIES, Pain, QuoteRef, Theme
from painminer.prompts import load_prompt

MIN_THEMES = 8
MAX_THEMES = 25
SAMPLE_PER_CLUSTER = 20


def target_themes(n: int, min_themes: int = MIN_THEMES, max_themes: int = MAX_THEMES) -> int:
    t = round(math.sqrt(n) / 2.5)
    return max(1, min(n, max(min(min_themes, n // 3), min(max_themes - 5, t))))


def cluster_vectors(
    x: NDArray[np.float64], min_themes: int = MIN_THEMES, max_themes: int = MAX_THEMES
) -> NDArray[np.int64]:
    """Return a cluster label per row.

    HDBSCAN finds dense groups first. If it finds more groups than we want, their centroids are
    merged with average-linkage agglomerative clustering (over-cluster, then merge). If HDBSCAN
    finds too few groups or too much noise, Ward agglomerative clustering is the fallback.
    Noise points are attached to the nearest cluster so every pain belongs to a theme.
    """
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n < 6:
        return np.zeros(n, dtype=np.int64)
    from sklearn.cluster import HDBSCAN, AgglomerativeClustering

    target = target_themes(n, min_themes, max_themes)
    labels: NDArray[np.int64] | None = None
    try:
        cand = np.asarray(
            HDBSCAN(min_cluster_size=max(3, n // 80), min_samples=2).fit_predict(x),
            dtype=np.int64,
        )
        k = len(set(cand.tolist()) - {-1})
        noise = float(np.mean(cand == -1))
        if noise < 0.4 and k >= min(min_themes, n // 4):
            labels = _attach_noise(x, cand)
            if k > max_themes:
                labels = _merge_clusters(x, labels, target)
    except Exception:  # pragma: no cover - degenerate input
        labels = None
    if labels is None:
        labels = np.asarray(
            AgglomerativeClustering(n_clusters=target, linkage="ward").fit_predict(x),
            dtype=np.int64,
        )
    return _attach_noise(x, labels)


def _merge_clusters(
    x: NDArray[np.float64], labels: NDArray[np.int64], target: int
) -> NDArray[np.int64]:
    from sklearn.cluster import AgglomerativeClustering

    ids = sorted(set(labels.tolist()))
    if len(ids) <= target:
        return labels
    cents = np.stack([x[labels == c].mean(axis=0) for c in ids])
    norms = np.linalg.norm(cents, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    merged = AgglomerativeClustering(
        n_clusters=target, metric="cosine", linkage="average"
    ).fit_predict(cents / norms)
    remap = {c: int(m) for c, m in zip(ids, merged, strict=True)}
    return np.asarray([remap[c] for c in labels.tolist()], dtype=np.int64)


def _attach_noise(x: NDArray[np.float64], labels: NDArray[np.int64]) -> NDArray[np.int64]:
    ids = sorted(set(labels.tolist()) - {-1})
    if not ids:
        return np.zeros(len(labels), dtype=np.int64)
    cents = np.stack([x[labels == c].mean(axis=0) for c in ids])
    out = labels.copy()
    for i in np.where(labels == -1)[0]:
        out[i] = ids[int(np.argmax(cents @ x[i]))]
    # Merge singleton clusters into their nearest neighbour.
    counts = Counter(out.tolist())
    big = [c for c in ids if counts[c] >= 2]
    if big and len(big) < len(ids):
        bc = np.stack([x[out == c].mean(axis=0) for c in big])
        for c in ids:
            if counts[c] < 2:
                for i in np.where(out == c)[0]:
                    out[i] = big[int(np.argmax(bc @ x[i]))]
    # Relabel 0..k-1
    remap = {c: k for k, c in enumerate(sorted(set(out.tolist())))}
    return np.asarray([remap[c] for c in out.tolist()], dtype=np.int64)


def mask_products(pains: list[Pain]) -> list[str]:
    """Replace product names with a placeholder so clusters form around problems, not brands.

    Which product fails at what is shown separately (the product x theme heatmap).
    """
    names = sorted({pr for p in pains for pr in p.products_mentioned}, key=len, reverse=True)
    if not names:
        return [p.pain for p in pains]
    pat = re.compile("|".join(re.escape(n) for n in names), re.IGNORECASE)
    return [pat.sub("the product", p.pain) for p in pains]


def _cluster_payload(
    cid: int, members: list[Pain], x: NDArray[np.float64], idx: list[int]
) -> dict[str, Any]:
    cent = x[idx].mean(axis=0)
    order = np.argsort(-(x[idx] @ cent))
    sample = [members[i] for i in order[:SAMPLE_PER_CLUSTER]]
    wishes = [p.wish for p in members if p.wish][:6]
    prods: Counter[str] = Counter(pr for p in members for pr in p.products_mentioned)
    return {
        "id": cid,
        "size": len(members),
        "pains": [p.pain for p in sample],
        "wishes": wishes,
        "products": prods.most_common(5),
        "severity_avg": round(sum(p.severity for p in members) / len(members), 2),
    }


def _render_clusters(payload: list[dict[str, Any]]) -> str:
    parts = []
    for c in payload:
        lines = [f"## Cluster {c['id']} ({c['size']} pains, avg severity {c['severity_avg']})"]
        if c["products"]:
            lines.append("Products blamed: " + ", ".join(f"{n} ({k})" for n, k in c["products"]))
        lines += [f"- {p}" for p in c["pains"]]
        if c["wishes"]:
            lines.append("Wishes:")
            lines += [f"- {w}" for w in c["wishes"]]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _validate_names(expected: set[int]) -> Any:
    def check(data: dict[str, Any]) -> None:
        themes = data.get("themes")
        if not isinstance(themes, list) or not themes:
            raise ValueError("no themes returned")
        got = {int(c) for t in themes for c in t.get("cluster_ids", [])}
        if len(expected - got) > max(1, len(expected) // 5):
            raise ValueError(f"clusters not assigned: {sorted(expected - got)[:10]}")

    return check


CATEGORY_WEIGHT = 0.15


def with_categories(x: NDArray[np.float64], pains: list[Pain]) -> NDArray[np.float64]:
    """Append the extracted category as a one-hot feature, then re-normalize.

    Text vectors alone can pull together sentences that share words but not meaning ("lost a
    whole afternoon" and "clients get lost"). The category the extractor assigned is a cheap,
    meaningful signal that keeps a pricing complaint out of a reliability theme.
    """
    if len(x) == 0:
        return x
    onehot = np.zeros((len(pains), len(CATEGORIES)), dtype=np.float64)
    for i, p in enumerate(pains):
        onehot[i, CATEGORIES.index(p.category)] = CATEGORY_WEIGHT
    out = np.hstack([x, onehot])
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.asarray(out / norms, dtype=np.float64)


def select_quotes(pains: list[Pain], k: int = 5) -> list[QuoteRef]:
    """Top verified quotes: on-topic first (the theme's main category), then highest severity,
    one per thread, readable length."""
    cats = Counter(p.category for p in pains)
    main = cats.most_common(1)[0][0] if cats else ""
    ranked = sorted(
        (p for p in pains if p.verified),
        key=lambda p: (
            p.category == main,
            p.severity,
            30 <= len(p.quote) <= 300,
            p.relevance,
            p.item_score,
        ),
        reverse=True,
    )
    out: list[QuoteRef] = []
    threads: set[str] = set()
    for p in ranked:
        if p.thread_id in threads:
            continue
        threads.add(p.thread_id)
        out.append(quote_ref(p))
        if len(out) >= k:
            break
    return out


def quote_ref(p: Pain) -> QuoteRef:
    return QuoteRef(
        pain_id=p.id,
        quote=p.quote,
        pain=p.pain,
        permalink=p.permalink,
        community=p.display_community,
        severity=p.severity,
        products=p.products_mentioned,
        user_type=p.user_type,
        created_utc=p.created_utc,
    )


def build_theme(
    theme_id: str, name: str, summary: str, wish: str, sentiment: str, pains: list[Pain]
) -> Theme:
    prods: Counter[str] = Counter(pr for p in pains for pr in p.products_mentioned)
    trend: Counter[str] = Counter(p.month for p in pains)
    return Theme(
        id=theme_id,
        name=name,
        summary=summary,
        wish_summary=wish,
        sentiment=sentiment,
        pain_ids=[p.id for p in pains],
        count=len(pains),
        unique_threads=len({p.thread_id for p in pains}),
        severity_avg=round(sum(p.severity for p in pains) / max(1, len(pains)), 2),
        top_products=prods.most_common(5),
        categories=dict(Counter(p.category for p in pains).most_common()),
        user_types=dict(Counter(p.user_type for p in pains).most_common()),
        wtp_count=sum(p.willingness_to_pay_signal for p in pains),
        switching_count=sum(p.switching_signal for p in pains),
        trend=dict(sorted(trend.items())),
        top_quotes=select_quotes(pains),
    )


async def build_themes(
    topic: str,
    pains: list[Pain],
    embedder: Embedder,
    llm: LLMClient,
    model: str,
) -> list[Theme]:
    if not pains:
        return []
    x = with_categories(embedder.embed(mask_products(pains)), pains)
    labels = cluster_vectors(x)
    groups: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels.tolist()):
        groups[int(lab)].append(i)
    payload = [
        _cluster_payload(cid, [pains[i] for i in idx], x, idx)
        for cid, idx in sorted(groups.items())
    ]
    req = LLMRequest(
        stage="cluster",
        task="name_themes",
        model=model,
        system=load_prompt("name_themes").text,
        user=f"Research topic: {topic}\n\n{_render_clusters(payload)}",
        schema=schemas.NAME_THEMES,
        max_tokens=8_000,
        effort="medium",
        expected_output_tokens=150 * len(payload),
        payload={"topic": topic, "clusters": payload},
        validate=_validate_names(set(groups)),
    )
    res = await llm.run_one(req)
    named: list[dict[str, Any]]
    if res.ok and res.data:
        named = list(res.data["themes"])
    else:  # budget reached or model failure: rule-based names keep the report usable
        named = (await OfflineLLM().call(req))[0]["themes"]

    assigned: set[int] = set()
    specs: list[tuple[dict[str, Any], list[Pain]]] = []
    for t in named:
        cids = [
            int(c) for c in t.get("cluster_ids", []) if int(c) in groups and int(c) not in assigned
        ]
        if not cids:
            continue
        assigned.update(cids)
        specs.append((t, [pains[i] for c in cids for i in groups[c]]))
    leftovers = [c for c in groups if c not in assigned]
    if leftovers:
        fallback = OfflineLLM()._task_name_themes(
            {"clusters": [p for p in payload if p["id"] in leftovers]}
        )["themes"]
        for t in fallback:
            specs.append((t, [pains[i] for c in t["cluster_ids"] for i in groups[c]]))

    specs.sort(key=lambda s: len(s[1]) * (sum(p.severity for p in s[1]) / len(s[1])), reverse=True)
    if len(specs) > MAX_THEMES:
        head, tail = specs[: MAX_THEMES - 1], specs[MAX_THEMES - 1 :]
        merged = [p for _, ps in tail for p in ps]
        head.append(
            (
                {
                    "name": "Other complaints",
                    "summary": "Smaller themes, grouped.",
                    "wish_summary": "Mixed.",
                    "sentiment": "mixed",
                },
                merged,
            )
        )
        specs = head
    themes = [
        build_theme(
            f"t{n + 1}",
            str(t.get("name", f"Theme {n + 1}")).strip(),
            str(t.get("summary", "")).strip(),
            str(t.get("wish_summary", "")).strip(),
            str(t.get("sentiment", "frustrated")),
            ps,
        )
        for n, (t, ps) in enumerate(specs)
    ]
    for theme, (t, _) in zip(themes, specs, strict=True):
        theme.build_first = str(t.get("build_first") or "").strip()
    themes.sort(key=lambda th: th.score, reverse=True)
    for n, theme in enumerate(themes):
        theme.id = f"t{n + 1}"
    return themes
