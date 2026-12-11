---
name: pain-miner
description: Research what people hate, struggle with or wish for in a product category, using real Reddit and Hacker News threads, and produce a ranked report plus an interactive dashboard where every quote is verified word for word against its source. Use when the user asks what customers complain about, wants product ideas or market gaps, wants to know why people leave a competitor, wants pain points or "voice of customer" language for marketing, or says "pain miner". No API key needed.
---

# Pain Miner

You are the model in this workflow. Pain Miner fetches the threads, checks your quotes and does all
the counting and ranking; you read the threads and pull out the pains. No Anthropic API key is used.

## 0. Make sure the CLI is available

Run `painminer --version`. If it is missing, use one of these (first that works):

```bash
uvx --from git+https://github.com/shihabbukhari/painminer painminer --version
pipx install git+https://github.com/shihabbukhari/painminer
pip install git+https://github.com/shihabbukhari/painminer
```

If you used `uvx`, prefix every command below with `uvx --from git+https://github.com/shihabbukhari/painminer`.

## 1. Ask at most three short questions

Only ask what the user's message did not already say. Skip all of them if they said "just run it".

1. Goal: `idea` (find something to build), `improve` (fix my product), `compete` (beat a rival), or `marketing` (words customers use).
2. Audience, e.g. "small agencies" (optional).
3. For `compete`: which competitors. For `improve`: one line on their product.

## 2. Collect (no AI, about a minute)

```bash
painminer collect "<topic>" --goal idea --audience "small agencies" --competitors "Asana,ClickUp" \
  --subreddits "projectmanagement,agency,freelance,smallbusiness,asana,clickup" \
  --queries "project management tool,Asana,ClickUp,Jira,Trello,client portal" --threads 25
```

- Nobody needs a Reddit account or any key. Reddit is read from the PullPush public archive
  (it trails Reddit by a few weeks to months; `collect` prints the newest date). If the user ran
  `painminer init` with their own Reddit app, the live Reddit API is used instead.
- Pick 4 to 8 subreddits where the audience talks about this topic, and 5 to 8 short queries
  (product names and plain topic words, not sentences). Reddit search runs only inside those
  subreddits, and at most 40 searches per run.
- `--threads 25` gives a few hundred items, a good size to read in one session. Use 15 for a quick look, up to 60 for a deeper one.
- It prints the run folder. Inside it, `claude/INSTRUCTIONS.md` says what to extract and `claude/batch-NNN.md` hold the items.

## 3. Read and extract (your part)

1. Read `claude/INSTRUCTIONS.md` once.
2. For each `claude/batch-NNN.md`, read it and append one JSON line per item to `claude/pains.jsonl`, using the exact `item_id` from the batch. Items with nothing useful still get a line with empty lists.
3. Copy every `quote` character for character from the item. Never fix typos, join sentences or use ellipses. Anything that is not an exact span gets dropped at build time.
4. With many batches, hand them to subagents in parallel if you can (each writes its own `claude/pains-<n>.jsonl`; every `*.jsonl` in the folder is read).
5. Check progress any time: `painminer build <run folder> --status`.

## 4. Build

```bash
painminer build <run folder>
```

It verifies every quote, groups pains into themes, ranks opportunities, and writes:

- `dashboard.html`: open it in a browser (charts load once from cdn.jsdelivr.net).
- `report.md`: the written report with the goal section and a 3-step action plan.
- `data/`: pains, themes, opportunities, personas, language bank as JSON and CSV.

Then name the themes: read `claude/THEMES.md` (the clusters build made), write `claude/themes.json`
in the format it shows (keep its `signature`), and run `painminer build <run folder>` again. Without
this step the theme names are rule-based and read awkwardly.

Run `build` again after adding more lines; it rebuilds from your extractions.

## 5. Tell the user

Lead with the top finding in one sentence (theme, mentions, threads), then the top 3 opportunities
with one verbatim quote and its link each, then the suggested next step from the report. Give the
path to `dashboard.html` and offer to open it (`open` on macOS, `xdg-open` on Linux).

Rules:
- Every number comes from `report.md` or `data/`. Never estimate counts yourself.
- Quote only text that appears in `data/pains.json` (it was verified).
- Say clearly when the run is small (under 100 verified pains) that the ranking is indicative.

## Optional: API-key mode

For large unattended runs (1,000+ threads) the user can run `painminer init` and then
`painminer run "<topic>"`, which uses the Claude API with a cost estimate and budget.
