"""Configuration: ~/.painminer/config.toml merged with environment variables."""

from __future__ import annotations

import contextlib
import os
import tomllib
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel, Field

DEFAULT_CHEAP_MODEL = "claude-haiku-5-5"
DEFAULT_STRONG_MODEL = "claude-sonnet-5-5"


def home_dir() -> Path:
    """Pain Miner's state directory. Override with PAINMINER_HOME."""
    return Path(os.environ.get("PAINMINER_HOME", Path.home() / ".painminer")).expanduser()


class ModelsConfig(BaseModel):
    discover: str = DEFAULT_STRONG_MODEL
    filter: str = DEFAULT_CHEAP_MODEL
    extract: str = DEFAULT_CHEAP_MODEL
    cluster: str = DEFAULT_STRONG_MODEL
    synthesize: str = DEFAULT_STRONG_MODEL
    ask: str = DEFAULT_STRONG_MODEL


class RedditConfig(BaseModel):
    client_id: str = ""
    client_secret: str = ""
    username: str = ""  # used only in the User-Agent, as Reddit's API rules ask
    requests_per_minute: int = Field(default=90, ge=1, le=100)


class Config(BaseModel):
    anthropic_api_key: str = ""
    reddit: RedditConfig = Field(default_factory=RedditConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    embedder: str = "auto"  # auto | local | tfidf | voyage | openai
    embedding_model: str = "all-MiniLM-L6-v2"
    budget_usd: float = 10.0
    concurrency: int = Field(default=8, ge=1, le=64)
    reports_dir: str = "reports"

    @property
    def cache_path(self) -> Path:
        return home_dir() / "cache.db"

    def has_reddit(self) -> bool:
        return bool(self.reddit.client_id and self.reddit.client_secret)

    def has_anthropic(self) -> bool:
        return bool(self.anthropic_api_key)


def config_path() -> Path:
    return home_dir() / "config.toml"


def load_config(path: Path | None = None) -> Config:
    """Load config from TOML, then apply environment variable overrides."""
    p = path or config_path()
    data: dict[str, Any] = {}
    if p.exists():
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    cfg = Config.model_validate(data)
    env = os.environ
    if env.get("ANTHROPIC_API_KEY"):
        cfg.anthropic_api_key = env["ANTHROPIC_API_KEY"]
    if env.get("REDDIT_CLIENT_ID"):
        cfg.reddit.client_id = env["REDDIT_CLIENT_ID"]
    if env.get("REDDIT_CLIENT_SECRET"):
        cfg.reddit.client_secret = env["REDDIT_CLIENT_SECRET"]
    if env.get("REDDIT_USERNAME"):
        cfg.reddit.username = env["REDDIT_USERNAME"]
    return cfg


def save_config(cfg: Config, path: Path | None = None) -> Path:
    p = path or config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as fh:
        tomli_w.dump(cfg.model_dump(), fh)
    with contextlib.suppress(OSError):  # e.g. some Windows filesystems
        p.chmod(0o600)  # contains API secrets
    return p
