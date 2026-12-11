# Architecture

Pain Miner is a staged pipeline. Each stage reads the previous stage's saved output from `reports/<run>/data/`, writes its own, and marks itself done in `run_meta.json`. That makes runs resumable, makes partial reports possible, and means a re-run never pays twice for the same work.

```mermaid
flowchart TD
    subgraph CLI["cli.py (typer + rich)"]
        O[onboarding.py<br/>flags → brief → previous run → ≤3 questions]
        P[plan + cost estimate<br/>cost.estimate_run]
    end
    O --> P --> R[pipeline/runner.py]
    R --> D[discover.py] --> C[collect.py] --> F[filter.py] --> E[extract.py]
    E --> V[verify.py] --> K[cluster.py] --> S[synthesize.py] --> Z[personalize.py]
    Z --> M[render/report.py → report.md]
    Z --> H[render/dashboard.py → dashboard.html]
    C -.-> SRC[sources/reddit.py · hackernews.py · fixtures.py]
    F & E & K & S & Z -.-> L[llm.py: LLMClient]
    L -.-> A[AnthropicLLM<br/>structured outputs · cache_control · batches]
    L -.-> X[OfflineLLM<br/>rules over fixtures]
    L -.-> B[cost.py: CostTracker<br/>reserve → call → release]
    C & L -.-> Q[cache.py: SQLite]
```

## Modules

| Module | Role |
|---|---|
| `cli.py` | Commands, the plan panel, the `Proceed?` prompt, building the environment (sources, LLM, cache, budget) |
| `onboarding.py` | Resolves goal, audience and product context; reads briefs and product pages |
| `pipeline/runner.py` | Runs the stages in order, persists outputs, handles resume and budget stops |
| `pipeline/discover.py` | Picks subreddits and search queries (Sonnet), or takes them from flags |
| `pipeline/collect.py` | Searches and fetches threads; keeps top comments; redacts usernames |
| `pipeline/filter.py` | Haiku marks each item relevant or not, in batches |
| `pipeline/extract.py` | Haiku extracts pains, praise and switches as strict JSON |
| `pipeline/verify.py` | Checks each quote against its source text |
| `pipeline/cluster.py` | Embeds, clusters and names themes; builds theme stats |
| `pipeline/synthesize.py` | Findings, opportunities and product notes from theme summaries |
| `pipeline/personalize.py` | Goal section, opportunity rows, solve estimate, language bank, personas, competitor stats, switch flows, action plan |
| `render/` | Jinja templates for `report.md` and the self-contained `dashboard.html` |
| `commands/` | `ask`, `compare`, `personas`, `ideas`, `watch`, `export` |
| `llm.py` | Base client: cache lookup, budget reservation, schema validation, retries, token accounting |
| `llm_offline.py` | Deterministic stand-in for every model task |
| `schemas.py` / `prompts/` | JSON schemas and versioned prompts, one per task |
| `models.py` | Pydantic models for items, pains, themes, mentions, run context and run metadata |

## Data rules

- **The model never produces a number that reaches the report.** It returns ids, labels and short text. `analysis.py` and `personalize.py` compute counts, shares and scores from rows.
- **Every quote is traceable.** Each `Pain` and `Mention` keeps `item_id`, `thread_id` and `permalink`, and is only kept if `verify_quote` passes.
- **Model output is validated twice:** against the JSON schema by the API, then by Pydantic and task-specific checks (for example, theme ids must exist). Invalid ids are dropped, not trusted.
- **The strong model sees summaries, not raw posts.** Synthesis and personalization get theme summaries and computed numbers, which keeps cost flat as runs grow.

## Adding a model task

1. Add a schema to `schemas.py` (objects with `additionalProperties: false`, no `minItems`/`maxItems`).
2. Add a versioned prompt in `prompts/<task>.txt`.
3. Build an `LLMRequest` with `task="<task>"` and call `llm.run_one` or `llm.run_many`.
4. Add `OfflineLLM._task_<task>` so offline runs and tests work.
5. Add the stage to `cost.estimate_run` if it runs on every run.
