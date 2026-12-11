"""Generate the synthetic fixture dataset used by tests, `--offline` demos and examples/.

The posts are SYNTHETIC: written from templates, not collected from Reddit. Product names are
used for illustration only. Links point to example.com so nothing pretends to be a real thread.

    uv run python scripts/make_fixtures.py
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path

OUT = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "painminer"
    / "data"
    / "fixtures"
    / "pm_tools.jsonl"
)
SEED = 11

PRODUCTS = ["ClickUp", "Asana", "Notion", "Jira", "Monday.com", "Trello", "Basecamp", "Linear"]
SUBS = [
    "projectmanagement",
    "agency",
    "freelance",
    "startups",
    "clickup",
    "asana",
    "Notion",
    "jira",
    "smallbusiness",
    "SaaS",
]
WHO = {
    "freelancer": [
        "Freelancer here, six clients at the moment.",
        "I freelance solo.",
        "Solo contractor here.",
    ],
    "agency": ["We run a 12-person agency.", "Agency owner here.", "Our agency has 20 people."],
    "startup": [
        "We're an early stage startup.",
        "Small team of five founders here.",
        "Seed-stage startup, 8 people.",
    ],
    "enterprise": [
        "I work at a 3,000-person company.",
        "Big corporate setup here.",
        "Our IT department picked it for 2,000 users.",
    ],
    "developer": [
        "Developer here.",
        "I lead a dev team of 15 engineers.",
        "Engineering manager here.",
    ],
    "unknown": ["Honestly?", "Ugh.", "Not gonna lie."],
}

# theme key -> (products it hits, complaint sentences, wishes, weight, trend)
THEMES: dict[str, dict] = {
    "seat_pricing": {
        "products": ["Monday.com", "Asana", "ClickUp"],
        "who": ["agency", "freelancer", "startup"],
        "pains": [
            "{p} per-seat pricing is insane once you add clients as guests.",
            "We pay for 15 seats on {p} but half the team logs in once a month, which is ridiculous.",
            "{p} forces you into seat bundles of five, so adding one person costs us like $60 more.",
            "The pricing on {p} punishes you for growing, every new hire is another seat.",
            "I hate that {p} charges full price for people who only need to view a board.",
        ],
        "wishes": [
            "I'd happily pay $50/mo flat for unlimited viewers.",
            "I just want free view-only seats for clients.",
            "I wish there was usage-based pricing instead of seats.",
        ],
        "praise": [
            "Basecamp's flat pricing works great, adding clients costs nothing.",
            "Trello's pricing is great for us, viewers don't need paid seats.",
        ],
        "praise_rate": 0.3,
        "weight": 1.6,
        "trend": 1.4,
    },
    "slow_boards": {
        "products": ["ClickUp", "Jira", "Notion"],
        "who": ["agency", "startup", "developer"],
        "pains": [
            "{p} is so slow, our board with 400 tasks takes 10 seconds to load.",
            "Every update makes {p} slower and the lag when switching views drives me crazy.",
            "{p} eats 2GB of memory in Chrome and the laptop fan never stops.",
            "Opening a task in {p} takes several seconds, it's painfully sluggish.",
            "Search in {p} is so slow that we stopped using it and just scroll.",
        ],
        "wishes": [
            "I just want something that loads instantly like Linear.",
            "I wish it was a native app that doesn't lag.",
        ],
        "praise": [
            "Linear loads big boards instantly, it's great.",
            "Linear is fast even with thousands of tasks, love it.",
        ],
        "praise_rate": 0.4,
        "weight": 1.5,
        "trend": 1.2,
    },
    "bloat": {
        "products": ["ClickUp", "Jira", "Monday.com"],
        "who": ["freelancer", "startup", "unknown"],
        "pains": [
            "{p} has too many features and the learning curve is steep for my team.",
            "Setting up {p} took us two weeks and people still find it overwhelming.",
            "{p} feels bloated, there are five ways to do everything and none of them are obvious.",
            "Onboarding new people to {p} is a nightmare because it's so complicated.",
        ],
        "wishes": [
            "I just want simple lists, boards and due dates.",
            "I wish there was a simple mode that hides everything else.",
        ],
        "praise": [
            "Trello is simple and works well, no learning curve at all.",
            "Basecamp keeps features simple and the team loves it.",
        ],
        "praise_rate": 0.3,
        "weight": 1.3,
        "trend": 1.0,
    },
    "notion_deps": {
        "products": ["Notion", "Trello"],
        "who": ["startup", "freelancer", "developer"],
        "pains": [
            "{p} is fine for docs but as a task manager it falls apart once you need dependencies.",
            "There is no way to do real Gantt charts in {p} without hacky workarounds.",
            "{p} lacks proper task dependencies, so we track blockers in a separate spreadsheet.",
            "Recurring tasks in {p} are missing basic options we need every week.",
        ],
        "wishes": [
            "I'd pay more for Notion with real dependencies and timelines.",
            "I wish it had a proper timeline view with dependencies.",
        ],
        "praise": ["Asana's timeline view handles task dependencies well."],
        "praise_rate": 0.05,
        "weight": 1.2,
        "trend": 1.1,
    },
    "mobile": {
        "products": ["ClickUp", "Asana", "Monday.com"],
        "who": ["agency", "freelancer", "unknown"],
        "pains": [
            "The {p} mobile app is clunky and takes too many taps to add a simple task.",
            "The {p} mobile UI is confusing, half the buttons are hidden behind menus.",
            "Notifications on the {p} mobile app don't open the right task, which is so annoying.",
        ],
        "wishes": ["I want a mobile app that lets me add a task in one tap."],
        "praise": ["Trello's mobile app works well for quick updates."],
        "praise_rate": 0.06,
        "weight": 0.9,
        "trend": 0.9,
    },
    "sync_bugs": {
        "products": ["ClickUp", "Notion", "Asana"],
        "who": ["agency", "startup", "unknown"],
        "pains": [
            "{p} crashed and we lost a whole afternoon of task updates.",
            "Sync between desktop and web in {p} is broken, edits just disappear.",
            "We had an outage on {p} during a client deadline and support said nothing.",
            "Automations in {p} randomly fail with an error and nobody notices for days.",
        ],
        "wishes": ["I just need it to never lose data, that's the bare minimum."],
        "praise": ["Linear has been reliable for us, no lost updates in a year."],
        "praise_rate": 0.12,
        "weight": 1.1,
        "trend": 1.3,
    },
    "client_portal": {
        "products": ["Asana", "ClickUp", "Basecamp"],
        "who": ["freelancer", "agency"],
        "pains": [
            "There is no clean way to share a project view with my clients in {p}.",
            "My clients get lost in {p} because they see every internal task and comment.",
            "{p} has no proper client portal, so I end up sending status updates by email anyway.",
            "Giving clients access to {p} means they can see internal notes, which is a problem.",
        ],
        "wishes": [
            "I'd happily pay $30/mo for a client portal that shows a timeline and approvals.",
            "I wish clients could see progress without an account.",
            "I want a branded client view with just milestones and files.",
        ],
        "praise": [],
        "praise_rate": 0.0,
        "weight": 1.3,
        "trend": 1.5,
    },
    "time_tracking": {
        "products": ["Asana", "Trello", "Notion"],
        "who": ["freelancer", "agency"],
        "pains": [
            "{p} has no built-in time tracking so I juggle Harvest and Toggl integrations.",
            "The Harvest integration with {p} breaks every few weeks and I lose billable hours.",
            "Exporting time logs from {p} to invoices is a manual mess.",
        ],
        "wishes": ["I would pay for time tracking and invoicing built right into the task list."],
        "praise": ["Basecamp works fine with Harvest for time tracking."],
        "praise_rate": 0.04,
        "weight": 1.0,
        "trend": 1.0,
    },
    "support": {
        "products": ["Monday.com", "ClickUp", "Jira"],
        "who": ["enterprise", "agency", "unknown"],
        "pains": [
            "{p} support took nine days to answer a billing ticket.",
            "Customer service at {p} just sends links to docs that don't answer the question.",
            "We got double charged by {p} and nobody answers support emails.",
        ],
        "wishes": ["I want a real human to answer within a day."],
        "praise": ["Basecamp support answered our billing ticket within an hour, great."],
        "praise_rate": 0.1,
        "weight": 0.8,
        "trend": 0.8,
    },
    "jira_config": {
        "products": ["Jira"],
        "who": ["developer", "enterprise"],
        "pains": [
            "Jira workflows need an admin for every tiny change, it's so complex.",
            "Our Jira setup has 40 custom fields and nobody understands the configuration anymore.",
            "Configuring Jira boards is a full-time job at our company.",
        ],
        "wishes": ["I wish Jira had sane defaults that just work for small teams."],
        "praise": [
            "Linear needs zero setup and no custom fields, love it.",
            "Linear was set up in an afternoon, the team loves it.",
        ],
        "praise_rate": 0.3,
        "weight": 0.9,
        "trend": 0.9,
    },
    "paywall": {
        "products": ["Trello", "Notion", "ClickUp"],
        "who": ["freelancer", "startup", "unknown"],
        "pains": [
            "{p} moved basic features behind a paywall after we committed to it.",
            "The price hike on {p} this year doubled what we pay for the same thing.",
            "{p} limits automations on the cheaper tier so it's useless for us.",
        ],
        "wishes": ["I want transparent pricing that doesn't change every year."],
        "praise": ["Trello's free plan works well, the basic features are not paywalled."],
        "praise_rate": 0.05,
        "weight": 1.0,
        "trend": 1.6,
    },
    "notifications": {
        "products": ["Asana", "ClickUp", "Jira"],
        "who": ["enterprise", "agency", "unknown"],
        "pains": [
            "{p} sends so many notifications that everyone ignores them.",
            "I get 200 emails a day from {p}, the notification settings are confusing.",
        ],
        "wishes": ["I wish it sent one daily digest instead of every little change."],
        "praise": ["Linear's notifications are great, one clean inbox."],
        "praise_rate": 0.15,
        "weight": 0.7,
        "trend": 1.0,
    },
}
SWITCH = [
    "We switched from {p} to {alt} last month.",
    "I'm leaving {p} for {alt} because of this.",
    "We're evaluating {alt} as an alternative to {p}.",
    "Cancelled {p} and moved to {alt}, no regrets so far.",
]
# Where people say they moved to. Weighted so the switch flows have a shape worth reading.
ALTERNATIVES = {
    "Linear": 3.0,
    "Basecamp": 2.2,
    "Trello": 2.0,
    "Notion": 1.4,
    "Asana": 1.0,
    "ClickUp": 0.8,
    "Jira": 0.4,
    "Monday.com": 0.5,
}
PRAISE = {
    "Linear": ["Linear is fast and a joy to use.", "Linear's keyboard shortcuts are great."],
    "Trello": ["Trello is simple and works well for small boards."],
    "Basecamp": ["Basecamp's flat pricing works great for client work."],
    "Notion": ["Notion is great for docs and wikis."],
    "Asana": ["Asana's timeline view is solid for planning."],
    "ClickUp": ["ClickUp's docs feature is great."],
    "Jira": ["Jira is solid for big engineering orgs."],
    "Monday.com": ["Monday.com dashboards look great for execs."],
}
TITLES = [
    "Frustrated with {p}, is it just me?",
    "Alternative to {p}?",
    "Problem with {p} for our team",
    "Is {p} worth it anymore?",
    "Switching from {p}, what should we use?",
    "Why I hate {p} now",
    "{p} is driving me crazy",
]
NEUTRAL = [
    "We use Trello and honestly it does everything we need.",
    "Following, same question.",
    "Thanks, this is helpful!",
    "Basecamp has worked fine for us for years.",
    "What's your team size?",
    "Linear is great for engineering teams.",
    "This.",
]
SPAM = [
    "Check out my app TaskZen, we just launched and it's 50% off with code LAUNCH50!",
    "I built a tool for this, DM me for a referral link.",
]


def month_ts(rng: random.Random, trend: float) -> float:
    # 24 months back from Nov 2026; trend > 1 skews later.
    months = 23
    u = rng.random() ** (1 / trend) if trend >= 1 else 1 - (1 - rng.random()) ** trend
    k = int(u * months)
    year, month = 2025, 1 + k
    if month > 12:
        year, month = 2026, month - 12
    day = rng.randint(1, 27)
    return datetime(year, month, day, rng.randint(0, 23), tzinfo=UTC).timestamp()


def pick_alt(rng: random.Random, p: str) -> str:
    names = [x for x in ALTERNATIVES if x != p]
    return rng.choices(names, [ALTERNATIVES[x] for x in names])[0]


def praise(rng: random.Random, exclude: str) -> str:
    prod = rng.choices(list(ALTERNATIVES), list(ALTERNATIVES.values()))[0]
    if prod == exclude:
        prod = "Linear" if exclude != "Linear" else "Basecamp"
    return rng.choice(PRAISE[prod])


def make() -> list[dict]:
    rng = random.Random(SEED)
    keys = list(THEMES)
    weights = [THEMES[k]["weight"] for k in keys]
    items: list[dict] = []
    for n in range(240):
        key = rng.choices(keys, weights)[0]
        th = THEMES[key]
        p = rng.choice(th["products"])
        sub = rng.choice([s for s in SUBS if s.lower() in (p.lower().replace(".com", ""),)] or SUBS)
        who = rng.choice(th["who"])
        ts = month_ts(rng, th["trend"])
        pid = f"fixture:p{n:04d}"
        first, second = rng.sample(th["pains"], 2)
        body = [f"{rng.choice(WHO[who])} {first.format(p=p)}"]
        if rng.random() < 0.6:
            body.append(second.format(p=p))
        if rng.random() < 0.5:
            body.append(rng.choice(th["wishes"]))
        if rng.random() < 0.3:
            body.append(rng.choice(SWITCH).format(p=p, alt=pick_alt(rng, p)))
        n_comments = rng.randint(3, 12)
        post_title = rng.choice(TITLES).format(p=p)
        items.append(
            {
                "id": pid,
                "source": "fixture",
                "kind": "post",
                "thread_id": pid,
                "community": sub,
                "title": post_title,
                "body": " ".join(body),
                "score": int(rng.paretovariate(1.3) * 8),
                "created_utc": ts,
                "permalink": f"https://example.com/painminer-fixture/{pid.split(':')[1]}",
                "author": None,
                "num_comments": n_comments,
            }
        )
        for c in range(n_comments):
            r = rng.random()
            cid = f"fixture:c{n:04d}_{c:02d}"
            if r < 0.10:
                text = rng.choice(NEUTRAL)
            elif r < 0.12:
                text = praise(rng, p)
            elif r < 0.12 + 0.25 * THEMES[key]["praise_rate"] and THEMES[key]["praise"]:
                text = rng.choice(THEMES[key]["praise"])
            elif r < 0.22:
                text = rng.choice(SPAM)
            else:
                k2 = key if rng.random() < 0.55 else rng.choices(keys, weights)[0]
                t2 = THEMES[k2]
                p2 = p if p in t2["products"] and rng.random() < 0.6 else rng.choice(t2["products"])
                who2 = rng.choice(t2["who"])
                parts = [f"{rng.choice(WHO[who2])} {rng.choice(t2['pains']).format(p=p2)}"]
                if rng.random() < 0.35:
                    parts.append(rng.choice(t2["wishes"]))
                if rng.random() < 0.2:
                    parts.append(rng.choice(SWITCH).format(p=p2, alt=pick_alt(rng, p2)))
                text = " ".join(parts)
            items.append(
                {
                    "id": cid,
                    "source": "fixture",
                    "kind": "comment",
                    "thread_id": pid,
                    "community": sub,
                    "title": post_title,
                    "body": text,
                    "score": int(rng.paretovariate(1.5) * 3),
                    "created_utc": ts + rng.randint(600, 86400 * 5),
                    "permalink": f"https://example.com/painminer-fixture/{pid.split(':')[1]}#{cid.split(':')[1]}",
                    "author": None,
                    "parent_id": pid,
                }
            )
    return items


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    items = make()
    with OUT.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items to {OUT}")


if __name__ == "__main__":
    main()
