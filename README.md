# Pain Miner

**Find out what people actually hate about any product category, with every quote verified.**

Not answers. Evidence: thousands of real conversations, counted, verified and shaped around your goal.

Pain Miner reads Reddit and Hacker News threads about a topic, pulls out the complaints, requests and buying signals with Claude, and checks every quote word for word against the original post. Quotes that don't match are dropped, and the drop rate is reported. You get a Markdown report and an interactive dashboard that answer one question: *what should I do next?* Find an idea, improve your product, beat a competitor or write marketing copy.

![Pain Miner dashboard](docs/img/demo.gif)

- **Verified quotes.** Every quote is matched against its source text before it counts. No invented evidence.
- **Counts, not vibes.** Themes are ranked by mentions, severity, distinct threads, willingness to pay and switching signals. Code does the counting; the model only reads and names.
- **Shaped around your goal.** Up to three short questions (goal, audience, your product) change what the report leads with.
- **Bring your own key, see the cost first.** A plan and cost estimate are shown before anything is spent, and a hard budget stops the run with a partial report.

> The screenshots and `examples/` come from synthetic fixture posts bundled with the tool, so you can try everything with no keys and no network. Product names in them are for illustration.

## Use it as a Claude skill (no API key)

In Claude Code, add the plugin and ask in plain words:

```
/plugin marketplace add shihabbukhari/painminer
/plugin install painminer@painminer
```

> What do people hate about project management tools? I want a product idea for small agencies.

Claude asks at most three short questions, then:

1. runs `painminer collect "<topic>"`, which fetches Reddit and Hacker News threads with no AI and writes them in batches;
2. reads every batch itself and writes the pains, praise and switching signals to `claude/pains.jsonl`;
3. runs `painminer build <folder>`, which checks every quote word for word against its source, drops the ones that don't match, clusters, ranks and renders the dashboard and report.

The Claude session you are already using is the model, so there is no key to create and no API bill. The skill lives in [`skills/pain-miner/SKILL.md`](skills/pain-miner/SKILL.md); copy that folder into `~/.claude/skills/` to use it without the plugin. It needs a shell and network access to `api.pullpush.io` and `hn.algolia.com`, which Claude Code and Cowork have; the claude.ai chat sandbox may block it.

**No Reddit account needed.** Reddit's own API refuses anonymous requests, so without Reddit keys Pain Miner reads Reddit from the [PullPush](https://pullpush.io) public archive. Your Reddit account is never involved. The archive trails Reddit by a few weeks to months, and `collect` prints the newest date it saw. If you want live Reddit data, create a free Reddit app and run `painminer init`; the official API is then used instead.

## Quickstart (CLI)

```bash
pipx install git+https://github.com/shihabbukhari/painminer   # or: uv tool install git+...
painminer run "project management tools" --offline --threads 240
```

`--offline` uses the bundled fixtures and rule-based extraction: no keys, no network, no cost. Open `reports/project-management-tools-<date>/dashboard.html` when it finishes.

For a real run:

```bash
painminer init                                  # saves keys to ~/.painminer/config.toml (mode 600)
painminer run "project management tools" --threads 1000
```

```
Goal: compete · Audience: small agencies · Competitors: ClickUp, Asana  [Enter to continue, e to edit]
╭──────────────────────────── Plan ────────────────────────────╮
│ Topic: project management tools                              │
│ For: Goal: compete · Audience: small agencies · Competitors: │
│      ClickUp, Asana                                          │
│ Sources: reddit, hackernews                                  │
│ Subreddits found: r/projectmanagement, r/agency, r/clickup … │
│ Est. threads: ~1,000 | comments: ~12,000                     │
│ Est. AI cost: $1.27 | Est. time: 23 min                      │
│ Budget: $10.00 (stops gracefully with a partial report)      │
╰──────────────────────────────────────────────────────────────╯
Proceed? [Y/n]
```

### Keys

- **Anthropic.** Create an API key at [console.anthropic.com](https://console.anthropic.com/) and paste it into `painminer init`, or set `ANTHROPIC_API_KEY`.
- **Reddit (optional).** Without keys, Reddit is read from the PullPush public archive. For live data, create a "script" app at [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) and paste the client id and secret into `painminer init`. Pain Miner uses Reddit's official OAuth API with your app's identity and respects its rate limits. Hacker News needs no key (Algolia API).

Keys stay on your machine: `~/.painminer/config.toml` is written with `chmod 600`, and environment variables (`ANTHROPIC_API_KEY`, `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`) override it.

## Smart questions

Pain Miner needs three things to shape a report: your **goal**, your **audience**, and optionally **your product or competitors**. It asks only for what it doesn't already know, at most three questions, and uses arrow keys for the goal.

It fills them in, in this order:

1. **Flags:** `--goal idea|improve|compete|marketing`, `--audience`, `--context`, `--product-url`, `--competitors`.
2. **A brief or a long topic.** `--brief "I run Flowdesk, a client portal for small agencies, and we lose deals to ClickUp and Asana"` is read by a cheap model call that returns each field with a confidence.
3. **Your last run** on the same topic.

Anything known, or extracted with confidence of at least 0.75, is shown on one line for you to confirm:

```
Goal: compete · Audience: small agencies · Competitors: ClickUp, Asana  [Enter to continue, e to edit]
```

Give `--product-url` and Pain Miner reads your page and summarizes what your product already does, so the report can say which complaints you already solve. With `--yes`, or when there is no terminal (CI, cron), it never asks: the goal defaults to `idea` and the assumptions are printed and written to the report. The context is saved in `data/run_meta.json`.

## What you get for each goal

Every report opens with a **For your goal** section, then the same nine evidence sections. Every item carries its counts and at least one verified quote with a link. Model judgments are labeled as interpretation.

| Goal | The report leads with |
|---|---|
| `idea` | Top 5 opportunities: who it's for, the pain, the evidence (mentions, threads, severity, quotes), willingness to pay, how well it's solved today, what to build first |
| `improve` | Ranked requests and complaints, each marked **you already solve this**, **partly** or **gap** against your product's own description |
| `compete` | A weak-spot table per competitor, why people switch and to what, and complaints to use in your positioning |
| `marketing` | Headlines in customers' own words, hooks, objections to answer, and 20 post and ad ideas |

For every goal Pain Miner also writes:

- `data/opportunities.json`: frequency, severity, threads, willingness to pay, switching, and a **solve level** per theme. The solve level blends the praise-to-complaint ratio found in the data with the model's judgment, and it is labeled as an estimate.
- `data/language_bank.json`: phrases customers repeat, per theme, with counts. Each phrase is an exact substring of a verified quote.
- `data/personas.json`: 2 to 4 personas with counts, top themes, goals and quotes.
- A 3-step **action plan** where every step names its proof.

If you give an audience, pains from those authors count 1.5× in the rankings, and the report says so. Nothing is hidden: everyone's pains are still shown. The strong model only sees theme summaries and the numbers computed from them; it returns judgments keyed by theme, and code attaches the evidence.

## The dashboard

`dashboard.html` is one self-contained file you can open offline or email (charts load ECharts from a CDN once).

![Opportunity map](docs/img/opportunity-map.png)

- **Overview:** the **top finding** first (the strongest opportunity with its mentions, threads, severity and the suggested next step), then **every theme ranked** with a bar sized by mentions, solve level, products, willingness to pay and a verified quote (click a row to filter), the **For your goal** panel with the action plan, themes by mentions, the **opportunity map** (x = mentions, y = severity, size = threads, color = solve level; the underserved corner is shaded; hover shows the summary and top quote; click filters everything), a product × theme heatmap and a category treemap.
- **Quote explorer:** filter by theme, product, persona, subreddit and severity, or search. Export the current filter as **CSV or JSON**.
- **Compete** (goal `compete`): share of complaints per competitor and a Sankey of product → reason → destination.
- **Improve** (goal `improve`): a gap chart colored by already solved, partly and gap.
- **Language bank:** recurring phrases per theme with **Copy** buttons (plus hooks, objections and post ideas for `marketing`).
- **Personas:** persona cards with mini charts and quotes.
- **Trends:** theme mentions over time, and **What changed** since your last `watch` run.
- **Copy PNG** on every chart (it downloads the image when your browser won't copy one).

| Compete | Language bank | Personas |
|---|---|---|
| ![Compete](docs/img/compete.png) | ![Language bank](docs/img/language-bank.png) | ![Personas](docs/img/personas.png) |

## Example output

[`examples/project-management-tools/`](examples/project-management-tools/) (goal `idea`) and [`examples/project-management-tools-compete/`](examples/project-management-tools-compete/) (goal `compete`) are complete runs on the synthetic fixtures. Regenerate them with `uv run python scripts/make_examples.py`.

```
reports/<topic>-<date>/
  report.md               goal section + 9 sections, every claim with counts and quotes
  dashboard.html          interactive, self-contained
  data/pains.json         every verified pain with its quote, link, severity, user type
  data/themes.json        themes with counts, products, trend, top quotes
  data/opportunities.json per-theme opportunity rows with the solve estimate
  data/language_bank.json recurring customer phrases, verbatim
  data/personas.json      2-4 evidence-based personas
  data/pains.csv          spreadsheet-friendly
  data/raw.jsonl          the posts and comments read (usernames redacted)
  data/run_meta.json      settings, context, models, prompt versions, tokens, cost
```

## Cost and time

Estimates for the default models (Haiku 5.5 to filter and extract, Sonnet 5.5 to name, synthesize and personalize), up to 60 comments per thread. `painminer run` prints its own estimate for your settings before asking to proceed.

| Threads | Standard | With `--batch` (50% off filter and extract) | Time (standard) |
|---:|---:|---:|---:|
| 100 | ~$0.40 | ~$0.35 | ~5 min |
| 1,000 | ~$1.30 | ~$0.85 | ~25 min |
| 5,000 | ~$4.75 | ~$2.60 | ~2 h |

Time is mostly Reddit's rate limit (about 90 requests a minute). The budget (`--budget`, default $10) reserves each call's worst case before sending it, so parallel calls can't overspend; when it is reached, the run stops and writes a partial report. `painminer resume` continues from the last finished stage, and cached calls cost nothing.

## Commands

| Command | What it does |
|---|---|
| `painminer collect "topic"` | Skill mode, step 1: fetch threads with no AI and write `claude/batch-*.md` for Claude to read |
| `painminer build <run>` | Skill mode, step 2: verify Claude's quotes, cluster, rank and render. `--status` shows progress |
| `painminer init` | Save your Reddit and Anthropic credentials to `~/.painminer/config.toml` |
| `painminer run "topic"` | Plan, estimate, ask, then collect, analyze and report. Flags: `--threads`, `--goal`, `--audience`, `--context`, `--product-url`, `--competitors`, `--brief`, `--budget`, `--batch`, `--subreddits`, `--sources`, `--keep-usernames`, `--offline`, `--dry-run`, `--yes` |
| `painminer resume <run>` | Continue a run that stopped (budget, interruption, error) |
| `painminer compare A B C` | Side-by-side complaint comparison of named products, with a Compare tab |
| `painminer ask <run> "question"` | Answer a question from a finished run, citing verified quotes |
| `painminer personas <run>` | 2 to 4 evidence-based personas (writes `personas.md`) |
| `painminer ideas <run>` | Product ideas ranked by evidence |
| `painminer watch "topic" --every 7d` | Re-run on a schedule and diff themes against the last run (new, rising, fading) |
| `painminer export <run> --format notion\|csv\|json` | Export for Notion (Markdown and CSV databases), spreadsheets or JSON pipelines |
| `painminer config` | Show where config and cache live, and which model each stage uses |

`painminer <command> --help` shows every option.

## How it works

```mermaid
flowchart LR
    A[Onboarding<br/>goal · audience · product] --> B[Discover<br/>subreddits + queries]
    B --> C[Collect<br/>Reddit OAuth or PullPush · HN Algolia<br/>SQLite cache · redaction]
    C --> D[Filter<br/>Haiku: relevant?]
    D --> E[Extract<br/>Haiku: pains, praise,<br/>switches as strict JSON]
    E --> F{Verify<br/>quote in source?}
    F -- no --> X[Dropped<br/>and counted]
    F -- yes --> G[Cluster<br/>local embeddings · HDBSCAN<br/>Sonnet names 8-25 themes]
    G --> H[Synthesize<br/>Sonnet on theme summaries]
    H --> I[Personalize<br/>scores, solve level, phrases,<br/>personas, goal section]
    I --> J[report.md<br/>dashboard.html<br/>data/*.json]
```

Each stage saves its output, so a run can resume from where it stopped. Prompts are versioned in [`src/painminer/prompts/`](src/painminer/prompts/), and the versions are recorded in `run_meta.json`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the details and [docs/DECISIONS.md](docs/DECISIONS.md) for why things are the way they are.

## Responsible use

- Pain Miner reads only public posts and follows each service's rate limits. With your own Reddit app it uses the official API; keep within [Reddit's Data API terms](https://redditinc.com/policies/data-api-terms). Without one it reads the PullPush public archive slowly (one request per second, at most 40 searches per run); check PullPush's own terms before heavy use.
- Usernames are redacted by default (`u/[redacted]`). Use `--keep-usernames` only when you have a reason to.
- Use the output to understand problems, not to target, contact or profile individuals.
- Quotes are short excerpts with links back to the source. Credit the community when you publish findings.
- Model judgments (solve levels, personas, suggestions) are labeled as interpretation. Check them against the quotes before you act on them.

## Roadmap

- More sources: app store reviews, G2 and Capterra (where terms allow), GitHub issues, Discord exports
- Sign in with `ant auth login` instead of pasting a key
- A `--since` window for watch runs and email digests
- Shareable dashboards with per-quote comments
- Non-English communities

## Contributing

Pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). Tests run with no network and no API calls:

```bash
uv sync
uv run pytest
uv run ruff check . && uv run mypy
```

## License

[MIT](LICENSE)
