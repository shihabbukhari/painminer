from __future__ import annotations

import httpx
import respx

from painminer.models import Item
from painminer.sources.base import SearchSpec
from painminer.sources.hackernews import HackerNewsSource, hn_query, hn_text, mentions_all
from painminer.sources.reddit import RedditSource, user_agent

TOKEN = {"access_token": "tok", "expires_in": 3600}


def post_json(pid: str = "abc", **kw: object) -> dict[str, object]:
    d = {
        "id": pid,
        "subreddit": "projectmanagement",
        "title": "ClickUp &amp; me",
        "selftext": "It is slow &gt; 10s",
        "score": 12,
        "created_utc": 1_760_000_000,
        "permalink": f"/r/projectmanagement/comments/{pid}/x/",
        "author": "alice",
        "num_comments": 3,
    }
    d.update(kw)
    return {"kind": "t3", "data": d}


def comment(cid: str, body: str, score: int, replies: object = "", author: str = "bob") -> dict:
    return {
        "kind": "t1",
        "data": {
            "id": cid,
            "body": body,
            "score": score,
            "author": author,
            "created_utc": 1_760_000_100,
            "parent_id": "t3_abc",
            "permalink": f"/r/pm/comments/abc/x/{cid}/",
            "replies": replies,
        },
    }


def src() -> RedditSource:
    return RedditSource("id", "secret", "me", requests_per_minute=6000, sleep_base=0.0)


def test_user_agent() -> None:
    assert user_agent("me") == "python:painminer:0.2.0 (by /u/me)"
    assert user_agent("") == "python:painminer:0.2.0"


@respx.mock
async def test_reddit_search_parses_and_unescapes() -> None:
    respx.post("https://www.reddit.com/api/v1/access_token").respond(json=TOKEN)
    route = respx.get("https://oauth.reddit.com/r/projectmanagement/search").respond(
        json={"data": {"children": [post_json(), post_json("nsfw", over_18=True)], "after": None}}
    )
    items = await src().search(
        SearchSpec("clickup slow", "projectmanagement", "year", "relevance", 100)
    )
    assert len(items) == 1
    it = items[0]
    assert it.id == "reddit:t3_abc" and it.title == "ClickUp & me" and it.body == "It is slow > 10s"
    assert it.permalink.startswith("https://www.reddit.com/r/projectmanagement/comments/abc")
    sent = route.calls[0].request
    assert sent.headers["user-agent"].startswith("python:painminer")
    assert sent.headers["authorization"] == "bearer tok"
    assert sent.url.params["restrict_sr"] == "1" and sent.url.params["t"] == "year"


@respx.mock
async def test_reddit_backs_off_on_429() -> None:
    respx.post("https://www.reddit.com/api/v1/access_token").respond(json=TOKEN)
    route = respx.get("https://oauth.reddit.com/search").mock(
        side_effect=[
            httpx.Response(429, headers={"retry-after": "0"}),
            httpx.Response(200, json={"data": {"children": [post_json()], "after": None}}),
        ]
    )
    items = await src().search(SearchSpec("x", None))
    assert len(items) == 1 and route.call_count == 2


@respx.mock
async def test_reddit_comments_flatten_and_skip() -> None:
    respx.post("https://www.reddit.com/api/v1/access_token").respond(json=TOKEN)
    tree = [
        {"data": {"children": [post_json()]}},
        {
            "data": {
                "children": [
                    comment(
                        "c1",
                        "Top &amp; level",
                        50,
                        replies={
                            "data": {
                                "children": [
                                    comment("c2", "nested reply", 5),
                                    {"kind": "more", "data": {}},
                                ]
                            }
                        },
                    ),
                    comment("c3", "[deleted]", 99),
                    comment("c4", "mod note", 80, author="AutoModerator"),
                    comment("c5", "low", 1),
                ]
            }
        },
    ]
    respx.get("https://oauth.reddit.com/comments/abc").respond(json=tree)
    post = Item(
        id="reddit:t3_abc",
        source="reddit",
        kind="post",
        thread_id="reddit:t3_abc",
        community="pm",
        title="T",
    )
    cs = await src().fetch_comments(post, 2)
    assert [c.body for c in cs] == ["Top & level", "nested reply"]
    assert all(c.thread_id == "reddit:t3_abc" and c.kind == "comment" for c in cs)


@respx.mock
async def test_reddit_check_communities() -> None:
    respx.post("https://www.reddit.com/api/v1/access_token").respond(json=TOKEN)
    respx.get("https://oauth.reddit.com/r/good/about").respond(
        json={
            "kind": "t5",
            "data": {"display_name": "Good", "subscribers": 50_000, "subreddit_type": "public"},
        }
    )
    respx.get("https://oauth.reddit.com/r/Good/new").respond(
        json={"data": {"children": [{"data": {"created_utc": 9_999_999_999}}]}}
    )
    respx.get("https://oauth.reddit.com/r/tiny/about").respond(
        json={
            "kind": "t5",
            "data": {"display_name": "tiny", "subscribers": 10, "subreddit_type": "public"},
        }
    )
    respx.get("https://oauth.reddit.com/r/missing/about").respond(404)
    res = await src().check_communities(["good", "tiny", "missing"])
    assert [(c.name, c.active) for c in res] == [
        ("Good", True),
        ("tiny", False),
        ("missing", False),
    ]


@respx.mock
async def test_hackernews_search_and_comments() -> None:
    respx.get("https://hn.algolia.com/api/v1/search").respond(
        json={
            "hits": [
                {
                    "objectID": "1",
                    "title": "Ask HN: Jira alternatives?",
                    "story_text": "<p>Jira is slow",
                    "points": 40,
                    "created_at_i": 1_760_000_000,
                    "author": "pg",
                    "num_comments": 2,
                }
            ]
        }
    )
    respx.get("https://hn.algolia.com/api/v1/items/1").respond(
        json={
            "children": [
                {
                    "id": 2,
                    "type": "comment",
                    "text": "Configuring it is a <i>nightmare</i>&#x27;s",
                    "created_at_i": 1_760_000_100,
                    "children": [{"id": 3, "type": "comment", "text": "agreed", "children": []}],
                }
            ]
        }
    )
    hn = HackerNewsSource(min_interval=0)
    posts = await hn.search(SearchSpec("jira", None, "all"))
    assert posts[0].id == "hackernews:1" and posts[0].body == "Jira is slow"
    cs = await hn.fetch_comments(posts[0], 10)
    assert [c.body for c in cs] == ["Configuring it is a nightmare's", "agreed"]
    assert cs[0].permalink == "https://news.ycombinator.com/item?id=2"


def test_hn_query_strips_reddit_phrasing() -> None:
    assert hn_query("switching from Asana") == ("asana", ["asana"])
    assert hn_query("project management tools frustrated") == (
        "project management tools",
        ["project", "management"],
    )
    assert mentions_all("Ask HN: Asana or Jira?", ["asana"])
    assert not mentions_all("Clicks Communicator", ["clickup"])


def test_hn_text() -> None:
    assert hn_text("a<p>b &amp; c") == "a\n\nb & c"
    assert hn_text(None) == ""


@respx.mock
async def test_reddit_archive_needs_no_account() -> None:
    from painminer.sources.reddit_archive import RedditArchiveSource

    respx.get("https://api.pullpush.io/reddit/search/submission/").respond(
        json={
            "data": [
                {
                    "id": "abc",
                    "subreddit": "agency",
                    "title": "Asana is too expensive",
                    "selftext": "Seats add up &amp; clients",
                    "created_utc": 1_780_000_000,
                    "permalink": "/r/agency/comments/abc/asana/",
                    "num_comments": 1,
                },
                {
                    "id": "zzz",
                    "subreddit": "agency",
                    "title": "Yoga pants",
                    "selftext": "",
                    "created_utc": 1_780_000_000,
                },
            ]
        }
    )
    respx.get("https://api.pullpush.io/reddit/search/comment/").respond(
        json={
            "data": [
                {"id": "c1", "body": "[removed]", "score": 9},
                {
                    "id": "c2",
                    "body": "We pay for 12 seats &amp; use 4.",
                    "score": 3,
                    "created_utc": 1_780_000_500,
                    "author": "x",
                },
                {"id": "c3", "body": "Rule reminder", "author": "AutoModerator"},
            ]
        }
    )
    src = RedditArchiveSource(min_interval=0)
    assert await src.search(SearchSpec("Asana", None, "year")) == []  # never site-wide
    posts = await src.search(SearchSpec("switching from Asana", "agency", "year"))
    assert [p.id for p in posts] == ["reddit:t3_abc"]
    assert posts[0].body == "Seats add up & clients" and posts[0].display_community == "r/agency"
    cs = await src.fetch_comments(posts[0], 10)
    assert [c.body for c in cs] == ["We pay for 12 seats & use 4."]
    assert cs[0].permalink == "https://www.reddit.com/r/agency/comments/abc/_/c2/"
    assert src.newest == 1_780_000_500
    await src.aclose()


@respx.mock
async def test_reddit_archive_down_skips_reddit() -> None:
    from painminer.sources.reddit_archive import RedditArchiveSource

    respx.get("https://api.pullpush.io/reddit/search/submission/").respond(status_code=503)
    src = RedditArchiveSource(min_interval=0)
    assert await src.search(SearchSpec("Asana", "agency", "year")) == []
    assert src.failures == 1
    await src.aclose()
