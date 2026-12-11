# Contributing

Thanks for helping. Bug reports, small fixes, new sources and better prompts are all welcome.

## Set up

```bash
git clone https://github.com/shihabbukhari/painminer && cd painminer
uv sync
uv run playwright install chromium   # only for the dashboard check
```

## Before you open a pull request

```bash
uv run pytest                      # no network, no API calls
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run painminer run "project management tools" --offline --threads 120 --yes --out /tmp/pm
uv run python scripts/check_dashboard.py /tmp/pm/dashboard.html
```

- Tests must not call real APIs. Use `OfflineLLM`, the fixtures, or `respx` for HTTP.
- A new model task needs a schema, a versioned prompt, an `OfflineLLM._task_<name>` handler and a test. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- Numbers in reports come from code, not from model output. Keep it that way.
- If you change prompts, bump the version line at the top of the prompt file.
- Record non-obvious choices in [docs/DECISIONS.md](docs/DECISIONS.md).
- If you change the dashboard or report, regenerate examples and screenshots:
  `uv run python scripts/make_examples.py && uv run python scripts/screenshots.py`.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`.

## Never commit

API keys, `~/.painminer/config.toml`, `.env` files, or `reports/` from real runs (they contain other people's posts).
