# Decisions

Short records of choices made while building Pain Miner, with the reason for each. Newest last.

## Core pipeline

**1. Code counts, the model reads.** Every number in the report (mentions, threads, severity averages, shares, willingness-to-pay and switching counts) is computed in Python from extracted rows. Model calls return labels, ids and short text only. This keeps the counts reproducible and makes it impossible for a model to invent a statistic.

**2. Verbatim quote verification is a hard gate.** A pain counts only if its quote is found in the source text after normalizing whitespace, quote marks, dashes and case (`pipeline/verify.py`). There is no fuzzy matching: a quote with an ellipsis passes only if every segment is found, in order, and each segment is long enough to mean something. Failed quotes are dropped by default and the drop rate is reported. `--keep-unverified` keeps them, flagged, for debugging.

**3. Haiku 5.5 for volume, Sonnet 5.5 for judgment.** Filtering and extraction run on `claude-haiku-5-5` (thinking off, effort low). Discovery, theme naming, synthesis and personalization run on `claude-sonnet-5-5` at medium effort. Each model is configurable per stage in `config.toml`.

**4. Structured outputs, not forced tool calls.** Calls use `output_config.format` with a JSON schema, then Pydantic validation and up to two retries with the validation error. Forced `tool_choice` is avoided because current models reject it. Every object schema sets `additionalProperties: false` and avoids `minItems`/`maxItems`; counts such as "exactly 20 post ideas" are enforced in code.

**5. Prompt caching and batches.** System prompts carry `cache_control`. `--batch` sends filter and extract through the Message Batches API at half price.

**6. Budget is reserved before each call.** `CostTracker.reserve()` adds a call's worst-case cost under a lock before sending, and releases the difference after. Parallel calls therefore can't all pass the check and overspend together. When the budget is hit, remaining stages are skipped and a partial report says so.

**7. Local embeddings, HDBSCAN with a fallback.** Clustering uses sentence-transformers when installed (`pip install painminer[embeddings]`) and TF-IDF + SVD otherwise, so the base install stays light. HDBSCAN finds dense groups first; when it finds too many, their centroids are merged with agglomerative clustering, and when it finds too few, Ward clustering picks a count between 8 and 25.

**8. Product names are masked before clustering.** Otherwise "ClickUp is slow" and "Jira is slow" land in different clusters by product instead of together by problem.

**9. SQLite cache for HTTP and model calls.** Keyed by request content, so re-runs and `resume` cost nothing for work already done. Offline and fixture runs use an in-memory cache, so a stale fixture search never leaks into a later run.

**10. Usernames redacted by default.** Stored as `u/[redacted]` unless `--keep-usernames` is passed.

**11. Offline mode is a real code path.** `OfflineLLM` implements every model task with rules and heuristics over the bundled synthetic fixtures. Tests, examples and screenshots all run with no keys and no network, and every new model task must add a `_task_<name>` handler.

**12. Praise and switches are extracted too.** The extraction step also returns first-hand praise ("Linear is fast") and switch mentions ("we moved from Asana to Linear"), each with a verified quote. Praise feeds the solve estimate; switches feed the compete views.

**13. Ruff ignores E501.** Prompts, help text and long string literals read better unwrapped; the formatter still wraps code at 100 columns.

## Follow-up: smart questions, personalization, visualization

**14. Three questions at most, asked only when needed.** Values come from flags first, then a `--brief` or a long topic (read by Haiku, which returns a confidence per field), then the previous run. Values with confidence ≥ 0.75 are shown on one confirmation line instead of being asked. The context question is asked only for `improve` and `compete` without a product. With `--yes` or no TTY nothing is asked, the goal defaults to `idea`, and assumptions are printed and written to the report.

**15. 0.75 confidence threshold.** Lower thresholds accepted guesses like "audience: people" from vague briefs; higher ones asked about fields the brief stated plainly.

**16. Product URL is fetched once, never offline.** The page text (title, meta description, headings, first paragraphs) is summarized into a short description and feature list. Offline runs record an assumption instead of fetching. A failed fetch becomes an assumption, not an error.

**17. Personalization is one Sonnet call on summaries.** `pipeline/personalize.py` computes opportunity rows, persona groups, competitor stats, switch flows and the language bank in code, then sends only theme summaries and those numbers to the model. The model returns judgments keyed by theme id (solve level, fit, build-first ideas, positioning, hooks, persona names). Code attaches counts and quotes, and drops any id the model invents.

**18. Solve level is a labeled estimate.** It blends the praise share in the data (praise ÷ (praise + complaints) for the theme) with the model's judgment, 50/50. Praise is matched to a theme by vocabulary overlap, weighted up when the praised product is one the theme complains about. The report and dashboard always call it an estimate.

**19. Audience weighting is 1.5×, visible and non-destructive.** Pains from the stated audience's user types count 1.5× in rankings. The report states the filter and the counts, and nobody's pains are removed.

**20. Opportunity score.** `weighted mentions × severity × (1 − 0.7 × solve score) × (1 + (WTP + switching) ÷ mentions)`. Simple enough to explain in one line of the report.

**21. Language bank phrases are substrings.** Phrases are 2–5 word spans that appear in at least two different verified quotes, never cross punctuation, and don't start or end with a stop word. Near-duplicate fragments are dropped. A test checks every phrase is an exact substring of a verified quote.

**22. Switch reasons come from the same post.** In product → reason → destination flows, the reason is the theme of the most severe verified pain in the same item. When there is none, the flow says "Reason not stated" rather than guessing.

**23. The extracted category is a clustering feature.** A small one-hot category vector (weight 0.15) is appended to each text vector. Without it, sentences sharing words but not meaning ("lost a whole afternoon", "clients get lost") merged. Representative quotes prefer the theme's main category.

**24. Visible fallback.** If the personalization call fails (budget, refusal, error), template wording fills the goal section and both the report and dashboard show a notice. Counts and quotes are unaffected.

**25. Dashboard keys don't collide.** The synthesis opportunity cards keep `opportunities`; the per-theme rows live in `opp_rows`. Goal-only panels (`compete`, `improve`, `marketing`) are `null` for other goals, which hides their tab.

**26. Sankey nodes are prefixed by layer.** Source nodes end in "▸" and destinations start with "▸", so a product that is both a source and a destination (ClickUp → Asana and Asana → ClickUp) can't create a cycle, which ECharts rejects.

**27. Copy-as-PNG falls back to download.** Image clipboard writes need a secure context and permission, and `file://` pages often have neither. The button copies when it can and downloads the PNG otherwise, with the panel color as background so dark-mode exports are not transparent.

**28. `personas` command reuses the personalization code.** Both write the same `data/personas.json` (2–4 personas) so the report, dashboard and command never disagree.

**29. Examples are synthetic and labeled.** `examples/` is generated from the bundled fixtures by `scripts/make_examples.py`, with `raw.jsonl` left out to keep the repo small. Every report and dashboard built from fixtures carries an "Example data" banner.

**30. Skill mode makes the Claude session the model.** `collect` runs discovery, collection and a light spam filter with no AI and writes items in batches of 25. Claude writes extractions as JSONL keyed by item id; `build` feeds them through `HostLLM`, so they go through the exact same verification, clustering, ranking and rendering as API runs. A quote Claude paraphrases is dropped just like one from the API. Items Claude did not answer fall back to the rule-based extractor, and `build` says how many.

**31. Every `claude/*.jsonl` file is read.** Subagents can each write their own file in parallel without locking; duplicate item ids are merged. `build --status` reports answered and missing items so a session can resume.

**32. Skill mode defaults are small.** 40 threads and 25 comments per thread, a few hundred items, is what one session can read carefully. API mode keeps the 1,000-thread default.

**33. Overview leads with the top finding, then the full ranked list.** Chosen from three directions built from Mobbin references (ranked list: Churnkey, Tally, Shopify; metric strip and big chart: Semrush, Front, Slack; top finding first: Churnkey, Profound, Mixpanel). The user picked the top finding plus the whole ranked list. For the `idea` goal, the goal panel no longer repeats the same five cards: what to build first is shown on each ranked row.



**34. Hacker News search favors on-topic, discussed threads.** Sorting by date returned the newest loose matches, mostly unrelated Show HN posts. The source now strips Reddit-style filler ("switching from", "hate"), ranks by relevance, keeps threads with at least 5 comments from the last three years, and requires the title (or an Ask/Tell HN body) to name the topic. A `search_version` in the cache key keeps old cached searches from being reused after such changes.

**35. In skill mode Claude names the themes.** `build` writes the clusters to `claude/THEMES.md` with a signature; Claude writes `claude/themes.json` and builds again. Names apply only when the signature matches the current clusters, so stale names never land on different pains.
\n

**36. Reddit without an account reads the PullPush archive.** Reddit's API returns 403 to anonymous requests, and asking every user to create a Reddit app stops most of them. Without credentials the `reddit` source reads api.pullpush.io instead: subreddit-scoped searches only (site-wide search is noisy), one request per second, at most 40 searches per run, retries on rate limits, and a failure skips Reddit instead of stopping the run. Archived comment counts are captured at archive time, so ranking relies on search hits and the topic appearing in the post. The newest date seen is printed so users know how fresh the data is. With credentials, the official OAuth API is used as before.

