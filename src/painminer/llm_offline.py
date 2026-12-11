"""A deterministic, rule-based stand-in for the LLM.

Used for: the test suite, generating ``examples/`` without keys, ``painminer run --offline``,
and as a fallback that still produces a (rougher) report when the budget runs out mid-run.

It only ever quotes real sentences from the source, and every quote still goes through the
real verifier. With ``simulate_paraphrase=True`` it deliberately mangles a small, deterministic
share of quotes, the way real models sometimes do, so the verification step has work to do.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from painminer.cost import CostTracker
from painminer.llm import LLMClient, LLMRequest, Usage
from painminer.textutil import split_sentences

COMPLAINT = re.compile(
    r"\b(hate|hated|frustrat\w*|annoy\w*|terrible|awful|slow\w*|lag\w*|crash\w*|bug\w*|"
    r"expensive|overpriced|pric\w*|cost\w*|can't|cannot|can not|doesn't|don't|won't|isn't|"
    r"missing|lacks?|lacking|wish|problem\w*|issues?|pain|broken|confusing|clunky|worst|"
    r"switch\w*|alternative\w*|cancel\w*|sucks?|nightmare|hard to|too many|unusable|lost|"
    r"sync\w*|no way to|forced|paywall\w*|bloat\w*|overwhelm\w*|steep|ridiculous|insane|"
    r"impossible|useless|nobody|never|leaving|left|ticket|outage|down again)\b",
    re.IGNORECASE,
)
SPAM = re.compile(
    r"(check out|we just launched|use code|promo code|% off|sign up now|i built|"
    r"my (new )?app|dm me|link in bio|affiliate|referral)",
    re.IGNORECASE,
)
NOISE = re.compile(r"^(following|same|this|\+1|thanks!?|lol|this\.|same here\.?)$", re.IGNORECASE)

CATEGORY_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "pricing",
        re.compile(
            r"pric|cost|expensive|\$|per[- ]seat|seat|plan|tier|paywall|"
            r"subscription|afford|overpriced|/mo\b|billing",
            re.I,
        ),
    ),
    (
        "reliability",
        re.compile(
            r"crash|bug|lost (?:a|our|my|all|the|data|work|hours|updates)|data loss|outage|down again|sync|broke|"
            r"glitch|disappear|corrupt|error",
            re.I,
        ),
    ),
    (
        "performance",
        re.compile(
            r"slow|lag|load|seconds|sluggish|heavy|memory|battery|"
            r"performance|freez",
            re.I,
        ),
    ),
    (
        "integration",
        re.compile(
            r"integrat|api|import|export|zapier|slack|github|calendar|"
            r"migrat|webhook|connect",
            re.I,
        ),
    ),
    (
        "support",
        re.compile(
            r"support|ticket|customer service|documentation|docs|"
            r"response time|nobody answers|account",
            re.I,
        ),
    ),
    (
        "complexity",
        re.compile(
            r"complex|overwhelm|learning curve|too many features|bloat|"
            r"setup|onboard|steep|confus|complicated",
            re.I,
        ),
    ),
    (
        "missing_feature",
        re.compile(
            r"missing|lack|no way to|doesn't have|does not have|"
            r"can't|cannot|wish it|no support for|feature",
            re.I,
        ),
    ),
    ("ux", re.compile(r"ui\b|ux|interface|clicks?|design|mobile|cluttered|ugly|navigation", re.I)),
]
INTENSE = re.compile(
    r"\b(unusable|nightmare|deal[- ]?breaker|cancel\w*|left|switched|lost|insane|worst|"
    r"hate|ridiculous|impossible|useless|furious|done with)\b",
    re.I,
)
WISH = re.compile(
    r"\b(i wish|wish it|i want|i'd love|would love|just want|just need|if only|would pay|i need|"
    r"we need|looking for)\b",
    re.I,
)
WTP = re.compile(r"\b(would pay|happily pay|pay for|i'd pay|worth paying|\$\d+|pay more)\b", re.I)
GOAL_RULES: list[tuple[str, str]] = [
    (
        "compete",
        r"\b(compet\w*|beat|vs\.?|versus|steal|win (?:customers|users) from|where .* fail)",
    ),
    (
        "marketing",
        r"\b(marketing|positioning|ads?|copy|headlines?|landing page|messaging|hooks?)\b",
    ),
    (
        "improve",
        r"\b(improve|my product|our product|roadmap|what to (?:fix|add|build next)|churn)\b",
    ),
    ("idea", r"\b(idea|build|startup|side project|opportunit\w*|niche|saas)\b"),
]
PRAISE = re.compile(
    r"\b(great|love|loves|loved|works (?:well|fine|great)|worked fine|does everything|"
    r"a joy|fast|reliable|solid|best|recommend|happy with|no complaints|nailed)\b",
    re.I,
)
SWITCH = re.compile(
    r"\b(switch\w*|moved (to|off|away)|migrat\w*|alternative\w*|left|leaving|cancel\w*|"
    r"replac\w*|ditch\w*)\b",
    re.I,
)
USER_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("agency", re.compile(r"\bagenc(y|ies)\b", re.I)),
    ("freelancer", re.compile(r"\b(freelanc\w*|my clients|solo|contractor)\b", re.I)),
    (
        "enterprise",
        re.compile(
            r"\b(enterprise|our company of|\d,?\d{3}[- ]person|it department|"
            r"compliance|sso|procurement|corporate)\b",
            re.I,
        ),
    ),
    ("developer", re.compile(r"\b(developer|dev team|engineer\w*|api|github|code|sprint)\b", re.I)),
    ("startup", re.compile(r"\b(startup|founder|seed|small team|early stage)\b", re.I)),
]
STOP = {
    "the",
    "a",
    "an",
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
    "were",
    "be",
    "been",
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
    "your",
    "their",
    "me",
    "us",
    "them",
    "so",
    "just",
    "like",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "not",
    "no",
    "very",
    "really",
    "too",
    "can",
    "can't",
    "cannot",
    "don't",
    "doesn't",
    "won't",
    "if",
    "when",
    "then",
    "than",
    "at",
    "as",
    "by",
    "from",
    "about",
    "into",
    "out",
    "up",
    "all",
    "any",
    "more",
    "most",
    "some",
    "such",
    "only",
    "own",
    "same",
    "other",
    "what",
    "which",
    "who",
    "whom",
    "how",
    "why",
    "where",
    "there",
    "here",
    "would",
    "could",
    "should",
    "will",
    "one",
    "get",
    "got",
    "make",
    "made",
    "much",
    "many",
    "also",
    "even",
    "still",
    "every",
    "because",
    "while",
    "users",
    "user",
    "people",
    "tool",
    "tools",
    "app",
    "thing",
    "things",
    "way",
    "lot",
}
CATEGORY_LABEL = {
    "pricing": "Pricing",
    "complexity": "Complexity",
    "performance": "Performance",
    "missing_feature": "Missing features",
    "reliability": "Reliability",
    "support": "Support",
    "integration": "Integrations",
    "ux": "UX",
    "other": "Other",
}


def _h(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16)


def classify(text: str) -> str:
    for cat, pat in CATEGORY_RULES:
        if pat.search(text):
            return cat
    return "other"


def user_type_of(text: str) -> str:
    for ut, pat in USER_RULES:
        if pat.search(text):
            return ut
    return "unknown"


_CLAUSE = re.compile(
    r",| once | so that | so it| so we| that we | because | which | but | and (?:the|it|half|we|i)\b| "
    r"when | after | without | since | during | like "
)
_LEAD = re.compile(r"^(?:the |our |my |honestly,? |ugh\.? )+", re.I)


def headline(pain: str, products: set[str], max_words: int = 9) -> str:
    """Turn a representative pain sentence into a short theme name."""
    t = _LEAD.sub("", pain.rstrip(".!? "))
    for pr in sorted(products, key=len, reverse=True):
        name = rf"{re.escape(pr)}(?:'s)?(?![a-z])"
        # Keep the sentence readable: "Search in X is slow" -> "Search in the tool is slow",
        # "makes X slower" -> "makes it slower", a leading "X ..." is simply dropped.
        t = re.sub(
            rf"(?i)(?:the )?{name} (mobile app|web app|desktop app|app|api|ui)\b", r"the \1", t
        )
        t = re.sub(rf"(?i)\b(in|from|with|on|of|for|to|about|at|by) {name}", r"\1 the tool", t)
        t = re.sub(rf"(?i)\b(setting up|set up|using|onboarding) {name}", r"\1", t)
        t = re.sub(rf"(?i)^(?:the )?{name}\s*", "", t)
        t = re.sub(rf"(?i)(?<![a-z]){name}", "it", t)
    t = re.sub(r"\s+", " ", re.sub(r"\b(in|on|of|from|with|at) (?=[,.]|$)", "", t)).strip(" ,")
    t = _LEAD.sub("", t)
    t = _CLAUSE.split(t, maxsplit=1)[0].strip(" ,")
    t = re.sub(r"^(is|are|has|have) ", "", t)
    words = t.split()[:max_words]
    while words and words[-1].lower() in STOP | {"in", "on", "of", "from", "with", "at", "to"}:
        words.pop()
    if len(words) < 2:
        return ""
    t = " ".join(words)
    return t[0].upper() + t[1:]


def distinctive_terms(groups: list[list[str]], exclude: set[str], n: int = 3) -> list[list[str]]:
    """Class-based TF-IDF: the phrases that set each cluster apart from the others."""
    import warnings

    warnings.filterwarnings("ignore", message="Your stop_words may be inconsistent")
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = [" ".join(g) for g in groups]
    if not any(d.strip() for d in docs):
        return [[] for _ in groups]
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words=sorted(STOP),
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b",
    )
    try:
        m = vec.fit_transform(docs)
    except ValueError:
        return [[] for _ in groups]
    vocab = vec.get_feature_names_out()
    out: list[list[str]] = []
    for row in range(m.shape[0]):
        scores = m[row].toarray().ravel()
        picked: list[str] = []
        for idx in scores.argsort()[::-1]:
            term = str(vocab[idx])
            if scores[idx] <= 0 or len(picked) >= n:
                break
            words = term.split()
            if any(w in exclude or w.replace("-", "") in exclude for w in words):
                continue
            if any(term in q or q in term for q in picked):
                continue
            picked.append(term)
        out.append(picked)
    return out


def keywords(texts: list[str], n: int = 3) -> list[str]:
    c: Counter[str] = Counter()
    for t in texts:
        words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z\-']+", t.lower()) if w not in STOP]
        c.update(set(words))
    return [w for w, _ in c.most_common(n)]


class OfflineLLM(LLMClient):
    name = "offline"
    use_cache = False

    def __init__(
        self,
        tracker: CostTracker | None = None,
        products: list[str] | None = None,
        simulate_paraphrase: bool = False,
    ) -> None:
        super().__init__(tracker or CostTracker(budget_usd=float("inf")), None, concurrency=64)
        self.products = products or []
        self.simulate_paraphrase = simulate_paraphrase

    async def call(self, req: LLMRequest) -> tuple[dict[str, Any], Usage]:
        handler = getattr(self, f"_task_{req.task}", None)
        if handler is None:
            raise ValueError(f"offline mode has no handler for task {req.task!r}")
        data: dict[str, Any] = handler(req.payload)
        return data, Usage()

    # -- discover -----------------------------------------------------------
    def _task_discover(self, p: dict[str, Any]) -> dict[str, Any]:
        topic: str = p["topic"]
        base = re.sub(r"[^a-z0-9]", "", topic.lower())
        products = list(dict.fromkeys([*(p.get("products_hint") or []), *self.products]))
        queries = [
            f"{topic} frustrated",
            f"hate {topic}",
            f"{topic} alternative",
            f"problem with {topic}",
            f"{topic} too expensive",
            f"switching {topic}",
        ]
        for prod in products[:8]:
            queries += [f"{prod} alternative", f"switching from {prod}"]
        communities = [base, "SaaS", "software", "productivity", "smallbusiness"]
        communities += [re.sub(r"[^A-Za-z0-9]", "", x) for x in products[:8]]
        return {"communities": communities, "queries": queries[:25], "products": products}

    # -- personalize --------------------------------------------------------------
    def _task_personalize(self, p: dict[str, Any]) -> dict[str, Any]:
        """Template judgments keyed by theme id; numbers and quotes are attached by code."""
        themes: list[dict[str, Any]] = p["themes"]
        by_id = {t["theme_id"]: t for t in themes}
        goal: str = p.get("goal") or "idea"
        audience: str = p.get("audience") or "the people complaining"
        top = [by_id[t] for t in p.get("top_themes", []) if t in by_id] or themes[:5]

        def lvl(t: dict[str, Any]) -> str:
            r = t.get("praise_ratio", 0)
            return "solved" if r >= 0.5 else "partly" if r >= 0.15 else "unsolved"

        def find(rx: str) -> dict[str, Any] | None:
            return next(
                (t for t in themes if re.search(rx, t["name"] + " " + t["summary"], re.I)), None
            )

        solve = [
            {
                "theme_id": t["theme_id"],
                "level": lvl(t),
                "reason": (
                    "Praise for existing tools is common here."
                    if lvl(t) == "solved"
                    else "Some tools get credit here, but complaints dominate."
                    if lvl(t) == "partly"
                    else "Almost nobody praises a current tool for this."
                ),
            }
            for t in themes
        ]
        names = {
            "freelancer": "The stretched freelancer",
            "agency": "The agency ops lead",
            "startup": "The scrappy founder",
            "enterprise": "The enterprise admin",
            "developer": "The engineering lead",
            "unknown": "The everyday user",
        }
        goals_by = {
            "freelancer": ["Keep clients informed without extra admin", "Pay for one simple tool"],
            "agency": ["Give clients visibility without paying for seats", "Track time and margin"],
            "startup": ["Move fast without setup overhead", "Keep tool costs flat as they grow"],
            "enterprise": ["Standardize work across many teams", "Pass security and admin review"],
            "developer": ["Plan work without leaving the keyboard", "Link issues to code"],
            "unknown": ["Get work organized with little setup", "Avoid surprise costs"],
        }
        personas = []
        for g in p.get("audience_groups", []):
            ut = g["user_type"]
            ts = g.get("themes") or ["day-to-day friction"]
            personas.append(
                {
                    "user_type": ut,
                    "name": names.get(ut, f"The {ut}"),
                    "description": f'Most often frustrated by "{ts[0]}"'
                    + (f' and "{ts[1]}".' if len(ts) > 1 else "."),
                    "goals": goals_by.get(ut, goals_by["unknown"]),
                }
            )
        out: dict[str, Any] = {
            "solve": solve,
            "fit": [],
            "build_first": [],
            "positioning": [],
            "hooks": [],
            "objections": [],
            "post_ideas": [],
            "personas": personas,
            "action_plan": [],
        }
        t0 = top[0] if top else None
        t1 = top[1] if len(top) > 1 else t0
        t2 = top[2] if len(top) > 2 else t1
        if goal == "idea":
            out["build_first"] = [
                {
                    "theme_id": t["theme_id"],
                    "suggestion": f'A narrow tool that fixes "{t["name"]}" for {audience}. Start '
                    "with a landing page and a waitlist posted where these threads live.",
                }
                for t in top[:5]
            ]
            steps = [
                ("Interview ten people from the top threads about", t0),
                ("Put a landing page in front of the same communities for", t1),
                ("Price it against what people already pay; check the signals on", t2),
            ]
        elif goal == "improve":
            steps = [
                ("Fix or ship first:", t0),
                ("Then address:", t1),
                ("Write a help article or changelog note on", t2),
            ]
        elif goal == "compete":
            seen: set[str] = set()
            for c in p.get("competitor_weak_spots", []):
                for tid in c.get("weak_spots", [])[:3]:
                    if tid in by_id and tid not in seen:
                        seen.add(tid)
                        out["positioning"].append(
                            {
                                "theme_id": tid,
                                "angle": f"Where {c['name']} users complain about "
                                f'"{by_id[tid]["name"]}", show how you handle it on day one.',
                            }
                        )
            steps = [
                ("Build a comparison page around", t0),
                ("Offer a migration path for people leaving over", t1),
                ("Target the communities complaining about", t2),
            ]
        else:
            out["hooks"] = [
                {"theme_id": t["theme_id"], "text": f'"{t["name"]}" sound familiar?'}
                for t in themes[:6]
            ]
            pairs = [
                (r"pric|pay|seat|tier|paywall|cost", "Another subscription is hard to justify."),
                (
                    r"setup|config|bloat|complex|learn|feature",
                    "Learning a new tool takes time we don't have.",
                ),
                (r"sync|export|integrat|migrat|import", "Moving our data over sounds risky."),
            ]
            for rx, text in pairs:
                t = find(rx)
                if t:
                    out["objections"].append({"theme_id": t["theme_id"], "text": text})
            formats = [
                "reddit post",
                "x post",
                "linkedin post",
                "ad",
                "landing page section",
                "email",
            ]
            angles = [
                'Share the most upvoted complaint about "{n}" and ask how others cope.',
                'Before/after: a week with and without "{n}".',
                'Ad: lead with the exact phrase people use for "{n}".',
                'A checklist for teams fighting "{n}".',
            ]
            ideas = []
            for k in range(20):
                t = themes[k % max(1, min(len(themes), 8))]
                ideas.append(
                    {
                        "theme_id": t["theme_id"],
                        "format": formats[k % len(formats)],
                        "text": angles[k % len(angles)].format(n=t["name"]),
                    }
                )
            out["post_ideas"] = ideas
            steps = [
                ("Rewrite your headline using the language around", t0),
                ("Answer the top objection tied to", t1),
                ("Run the first five post ideas on", t2),
            ]
        out["action_plan"] = [
            {"step": f'{label} "{t["name"]}".', "theme_ids": [t["theme_id"]]}
            for label, t in steps
            if t
        ]
        return out

    # -- onboarding --------------------------------------------------------------
    def _task_brief(self, p: dict[str, Any]) -> dict[str, Any]:
        """Rule-based brief reading: keyword goals, "for <audience>", named products."""
        text: str = p["text"]
        low = text.lower()
        goal, gconf = "", 0.0
        for g, rx in GOAL_RULES:
            if re.search(rx, low):
                goal, gconf = g, 0.85
                break
        aud = re.search(
            r"\b(?:for|sell to|selling to|aimed at|targeting) ((?:small |solo |freelance |indie |"
            r"b2b |enterprise |remote )*[a-z][a-z-]+(?: [a-z][a-z-]+)?)",
            low,
        )
        audience = aud.group(1) if aud and aud.group(1) not in STOP else ""
        audience = re.sub(r"\b(who|that|which|and|to|in|with|on)\b.*$", "", audience).strip()
        named = self._products_in(text, self.products)
        own = re.search(
            r"(?i:\b(?:i run|we run|i built|we built|my product|our product|i make|"
            r"we make))\s+([A-Z][\w.]+)",
            text,
        )
        product = own.group(1) if own else ""
        competitors = [n for n in named if n != product]
        caps = re.findall(
            r"\b(?:vs\.?|versus|than|against|like|compete with|competitors?)"
            r"\s+([A-Z][\w.]+(?:(?:,| and| or) [A-Z][\w.]+)*)",
            text,
        )
        for group in caps:
            for name in re.split(r",| and | or ", group):
                name = name.strip()
                if name and name != product and name not in competitors:
                    competitors.append(name)
        if goal == "compete":  # capitalized names mid-sentence are likely the competitors
            for name in re.findall(r"(?<=[a-z,] )([A-Z][a-z]+[A-Z]?\w*)", text):
                if (
                    name not in (product, "I")
                    and name.lower() not in STOP
                    and name not in competitors
                ):
                    competitors.append(name)
        m = re.search(
            r"([a-z]+(?: [a-z]+)? (?:tools?|apps?|software|platforms?|services?|"
            r"portals?|crms?))\b",
            low,
        ) or re.search(r"\b(?:on|in|about|around) ((?!the\b)[a-z]+ [a-z]+)", low)
        words = [w for w in re.findall(r"[a-z][a-z-]+", low) if w not in STOP]
        topic_hint = re.sub(r"^(a|an|the|our|my) ", "", m.group(1)) if m else " ".join(words[:3])
        return {
            "short_topic": topic_hint,
            "goal": {"value": goal, "confidence": gconf},
            "audience": {"value": audience, "confidence": 0.85 if audience else 0.0},
            "product": {"value": product, "confidence": 0.9 if product else 0.0},
            "competitors": {"value": competitors, "confidence": 0.9 if competitors else 0.0},
        }

    def _task_product_summary(self, p: dict[str, Any]) -> dict[str, Any]:
        text: str = p["text"].strip()
        if not text:
            return {"summary": "", "features": []}
        sents = split_sentences(text)
        feats = re.split(r",|;| and |\n", text)
        features = [f.strip(" .") for f in feats if 2 <= len(f.strip(" .").split()) <= 5][:12]
        return {"summary": " ".join(sents[:2]), "features": features}

    # -- filter ----------------------------------------------------------------
    def _task_filter(self, p: dict[str, Any]) -> dict[str, Any]:
        out = []
        for it in p["items"]:
            text: str = it["text"]
            hits = len(COMPLAINT.findall(text))
            if SPAM.search(text):
                rel, reason = 0.05, "promotion"
            elif len(text.strip()) < 25 or NOISE.match(text.strip()):
                rel, reason = 0.02, "no information"
            elif hits == 0 and PRAISE.search(text) and self._products_in(text, self.products):
                rel, reason = 0.55, "first-hand praise of a product"
            elif hits == 0:
                rel, reason = 0.3, "no problem or need stated"
            else:
                rel = min(0.98, 0.55 + 0.12 * hits)
                reason = "describes a problem or need"
            out.append(
                {
                    "id": it["id"],
                    "relevant": rel >= 0.5,
                    "relevance": round(rel, 2),
                    "reason": reason,
                }
            )
        return {"decisions": out}

    # -- extract ---------------------------------------------------------------
    def _products_in(self, text: str, known: list[str]) -> list[str]:
        found = []
        for prod in known:
            if re.search(rf"(?<![A-Za-z]){re.escape(prod)}(?![A-Za-z])", text, re.I):
                found.append(prod)
        return found

    def _task_extract(self, p: dict[str, Any]) -> dict[str, Any]:
        known: list[str] = list(p.get("products") or self.products)
        items_out = []
        for it in p["items"]:
            text: str = it["text"]
            pains: list[dict[str, Any]] = []
            title = it.get("title") or ""
            # A post title is context, not a first-hand report ("Why I hate X now").
            body = text[len(title) :] if title and text.startswith(title) else text
            sentences = split_sentences(body)
            wish_sentence = next((s for s in sentences if WISH.search(s)), None)
            for idx, sent in enumerate(sentences):
                if len(pains) >= 2:
                    break
                if len(sent) < 20 or SPAM.search(sent):
                    continue
                # Switching and wishes are signals on a pain, not pains by themselves.
                if not COMPLAINT.search(SWITCH.sub(" ", sent)):
                    continue
                if WISH.search(sent) and not re.search(
                    r"\b(hate|slow|crash|expensive)\b", sent, re.I
                ):
                    continue  # a wish, not a pain
                category = classify(sent)
                prods = self._products_in(sent, known) or self._products_in(text, known)[:1]
                sev = 2 + min(2, len(INTENSE.findall(text))) + (1 if "!" in sent else 0)
                quote = sent
                if self.simulate_paraphrase and _h(it["id"], str(idx)) % 19 == 0:
                    quote = _paraphrase(sent)
                pain = sent.rstrip(".!?")
                if len(pain) > 160:
                    pain = pain[:157].rsplit(" ", 1)[0] + "..."
                pains.append(
                    {
                        "pain": pain + ".",
                        "quote": quote,
                        "category": category,
                        "products_mentioned": prods,
                        "severity": max(1, min(5, sev)),
                        "wish": wish_sentence.strip() if wish_sentence else None,
                        "willingness_to_pay_signal": bool(WTP.search(text)),
                        "switching_signal": bool(SWITCH.search(text)),
                        "user_type": user_type_of(text),
                    }
                )
            items_out.append(
                {
                    "id": it["id"],
                    "pains": pains,
                    "praise": self._praise(sentences, known),
                    "switches": self._switches(sentences, known),
                }
            )
        return {"items": items_out}

    def _praise(self, sentences: list[str], known: list[str]) -> list[dict[str, str]]:
        out = []
        for sent in sentences:
            if not PRAISE.search(sent) or COMPLAINT.search(sent) or SWITCH.search(sent):
                continue
            prods = self._products_in(sent, known)
            if prods:
                out.append({"product": prods[0], "quote": sent})
        return out[:2]

    def _switches(self, sentences: list[str], known: list[str]) -> list[dict[str, str]]:
        if not known:
            return []
        alt = "|".join(re.escape(k) for k in sorted(known, key=len, reverse=True))
        patterns = [  # (regex, from-group, to-group, status)
            (rf"switched from ({alt}) to ({alt})", 1, 2, "switched"),
            (rf"(?:leaving|left) ({alt}) for ({alt})", 1, 2, "switched"),
            (rf"cancel\w* ({alt}) and moved to ({alt})", 1, 2, "switched"),
            (rf"moved (?:from|off) ({alt}) to ({alt})", 1, 2, "switched"),
            (rf"evaluating ({alt}) as an alternative to ({alt})", 2, 1, "considering"),
            (rf"(?:moved|moving) (?:our \w+ )?(?:off|away from) ({alt})", 1, 0, "switched"),
        ]
        out = []
        for sent in sentences:
            for rx, fg, tg, status in patterns:
                m = re.search(rx, sent, re.I)
                if m:
                    canon = {k.lower(): k for k in known}
                    out.append(
                        {
                            "from_product": canon[m.group(fg).lower()],
                            "to_product": canon[m.group(tg).lower()] if tg else "",
                            "status": status,
                            "quote": sent,
                        }
                    )
                    break
        return out[:2]

    # -- name themes -------------------------------------------------------------
    def _task_name_themes(self, p: dict[str, Any]) -> dict[str, Any]:
        clusters = p["clusters"]
        all_products = {str(pr[0]).lower() for c in clusters for pr in (c.get("products") or [])}
        all_products |= {x.lower() for x in self.products}
        terms = distinctive_terms([c["pains"] for c in clusters], exclude=all_products)
        themes = []
        used_names: set[str] = set()
        for c, kws in zip(clusters, terms, strict=True):
            pains: list[str] = c["pains"]
            cats = Counter(classify(x) for x in pains)
            cat = cats.most_common(1)[0][0] if cats else "other"
            label = CATEGORY_LABEL[cat]
            name = headline(pains[0], all_products) if pains else ""
            if not name:
                name = f"{label}: {kws[0]}" if kws else label
            base, k = name, 2
            while name in used_names:
                name = f"{base} ({k})"
                k += 1
            used_names.add(name)
            sev = float(c.get("severity_avg", 3.0))
            sentiment = "angry" if sev >= 4 else "frustrated" if sev >= 3 else "resigned"
            wishes: list[str] = c.get("wishes") or []
            example = min(pains, key=len) if pains else ""
            prods = [str(x[0]) for x in (c.get("products") or [])][:3]
            blamed = f" Most often about {', '.join(prods)}." if prods else ""
            themes.append(
                {
                    "cluster_ids": [c["id"]],
                    "name": name,
                    "summary": (
                        f"{c.get('size', len(pains))} pains about {label.lower()}"
                        f"{' (' + ', '.join(kws[:3]) + ')' if kws else ''}.{blamed} "
                        f'Typical: "{example}"'
                    ),
                    "wish_summary": wishes[0] if wishes else "No clear wish stated.",
                    "sentiment": sentiment,
                }
            )
        return {"themes": themes}

    # -- synthesize ----------------------------------------------------------------
    def _task_synthesize(self, p: dict[str, Any]) -> dict[str, Any]:
        themes = sorted(p["themes"], key=lambda t: t["mentions"] * t["severity_avg"], reverse=True)
        top = themes[0] if themes else None
        one = (
            f'The loudest problem in {p["topic"]} is "{top["name"]}" '
            f"({top['mentions']} mentions across {top['threads']} thread{'' if top['threads'] == 1 else 's'})."
            if top
            else f"Not enough evidence was found about {p['topic']}."
        )
        findings = [
            {
                "title": t["name"],
                "detail": (
                    f"{t['mentions']} mentions in {t['threads']} thread{'' if t['threads'] == 1 else 's'}, average severity "
                    f"{t['severity_avg']:.1f}/5. {t['summary']}"
                ),
                "theme_ids": [t["id"]],
            }
            for t in themes[:5]
        ]
        opp_src = sorted(
            themes, key=lambda t: (t["wtp"] + t["switching"]) * t["severity_avg"], reverse=True
        )
        opportunities = [
            {
                "title": f'Solve "{t["name"]}"',
                "gap": f"{t['wish_summary']} Current products in the data leave this unsolved.",
                "who": t.get("top_user_type") or "users in this category",
                "theme_ids": [t["id"]],
            }
            for t in opp_src[:4]
        ]
        notes = [
            {"product": pr["name"], "note": f"Most complaints are about {pr['top_theme']}."}
            for pr in p.get("products", [])
        ]
        wtp_total = sum(t["wtp"] for t in themes)
        sw_total = sum(t["switching"] for t in themes)

        def signal_line(total: int, key: str, what: str) -> str:
            if total == 0:
                return f"No pains in this sample {what}."
            top = max(themes, key=lambda t: t[key])["name"]
            return f'{total} pains {what}; the most come from "{top}".'

        return {
            "one_line_summary": one,
            "findings": findings,
            "opportunities": opportunities,
            "product_notes": notes,
            "wtp_summary": signal_line(wtp_total, "wtp", "carry a willingness-to-pay signal"),
            "switching_summary": signal_line(
                sw_total, "switching", "mention switching or evaluating alternatives"
            ),
        }

    # -- ask -------------------------------------------------------------------------
    def _task_ask(self, p: dict[str, Any]) -> dict[str, Any]:
        ev = p["evidence"]
        if not ev:
            return {"answer": "The run has no evidence that matches this question.", "cited": []}
        cats = Counter(e["category"] for e in ev)
        top_cat, n = cats.most_common(1)[0]
        cited = [e["n"] for e in ev[:5]]
        lines = [
            f"Of the {len(ev)} most relevant pains, {n} are about {top_cat.replace('_', ' ')}."
        ]
        for e in ev[:3]:
            lines.append(f"- {e['pain']} [{e['n']}]")
        return {"answer": "\n".join(lines), "cited": cited}

    # -- personas ----------------------------------------------------------------------
    def _task_personas(self, p: dict[str, Any]) -> dict[str, Any]:
        personas = []
        for g in p["groups"]:
            if g["user_type"] == "unknown" or g["count"] < 3:
                continue
            personas.append(
                {
                    "name": f"The {g['user_type']} who is fed up with {g['top_themes'][0][0]}"
                    if g["top_themes"]
                    else f"The {g['user_type']}",
                    "user_type": g["user_type"],
                    "who": f"{g['count']} pains in the data come from {g['user_type']}s.",
                    "goals": [
                        f"Get work done without fighting {c}" for c, _ in g["top_categories"][:2]
                    ],
                    "top_pains": [s["pain"] for s in g["samples"][:4]],
                    "what_they_want": g["wishes"][:3] or ["No clear wish stated."],
                    "buying_signals": (
                        f"{g['wtp']} willingness-to-pay and {g['switching']} switching signals."
                    ),
                    "evidence_ids": [s["n"] for s in g["samples"][:6]],
                }
            )
        return {"personas": personas}

    # -- ideas -------------------------------------------------------------------------
    def _task_ideas(self, p: dict[str, Any]) -> dict[str, Any]:
        themes = sorted(
            p["themes"],
            key=lambda t: t["mentions"] * t["severity_avg"] * (1 + t["wtp"] + t["switching"]),
            reverse=True,
        )
        ideas = []
        for t in themes[:6]:
            ideas.append(
                {
                    "title": f'A tool that fixes "{t["name"]}"',
                    "who_its_for": t.get("top_user_type") or "people in this category",
                    "the_pain": t["summary"],
                    "theme_ids": [t["id"]],
                    "what_to_build_first": [
                        f'Interview 5 people who posted about "{t["name"]}".',
                        f"Prototype the smallest fix for: {t['wish_summary']}",
                    ],
                    "risks": "Incumbents could ship the same fix; validate willingness to pay.",
                }
            )
        return {"ideas": ideas}

    # -- compare -----------------------------------------------------------------------
    def _task_compare(self, p: dict[str, Any]) -> dict[str, Any]:
        rows = []
        all_cats = set(p.get("categories", []))
        for prod in p["products"]:
            cats = sorted(prod["categories"].items(), key=lambda kv: kv[1], reverse=True)
            worst = [c for c, n in cats if n > 0][:3]
            absent = sorted(all_cats - {c for c, n in cats if n > 0})
            rows.append(
                {
                    "product": prod["name"],
                    "headline": (
                        f"{prod['name']} draws {prod['mentions']} complaints, mostly about "
                        f"{', '.join(worst) or 'nothing in particular'}."
                    ),
                    "strengths_by_absence": (
                        f"Rarely blamed for {', '.join(absent[:3])} (weak evidence)."
                        if absent
                        else "Blamed across every category."
                    ),
                    "worst_categories": worst,
                }
            )
        ranked = sorted(p["products"], key=lambda x: x["mentions"])
        verdict = (
            f"{ranked[0]['name']} draws the fewest complaints and {ranked[-1]['name']} the most; "
            "complaint volume partly reflects popularity."
            if ranked
            else "No products to compare."
        )
        return {"products": rows, "verdict": verdict}


def _paraphrase(sentence: str) -> str:
    """Mimic a model 'tidying up' a quote. The verifier must catch this."""
    swaps = [(" really ", " "), (" the ", " this "), (" is ", " was "), (" I ", " we ")]
    for a, b in swaps:
        if a in sentence:
            return sentence.replace(a, b, 1)
    return "Honestly, " + sentence
