"""Local SQLite cache so re-runs and interrupted runs never refetch or re-pay."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from painminer.models import Item

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    kind TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    data TEXT NOT NULL,
    fetched_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS items_thread ON items(thread_id);
CREATE TABLE IF NOT EXISTS searches (
    key TEXT PRIMARY KEY,
    ids TEXT NOT NULL,
    fetched_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS threads_done (
    thread_id TEXT PRIMARY KEY,
    max_comments INTEGER NOT NULL,
    fetched_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS communities (
    key TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    checked_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS llm (
    key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    response TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""

SEARCH_TTL = 7 * 24 * 3600  # search results go stale; threads do not
COMMUNITY_TTL = 30 * 24 * 3600


class Cache:
    """A small, thread-safe wrapper around one SQLite file."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- items -------------------------------------------------------------
    def put_items(self, items: Iterable[Item]) -> int:
        now = time.time()
        rows = [
            (it.id, it.source, it.kind, it.thread_id, it.model_dump_json(), now) for it in items
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO items(id, source, kind, thread_id, data, fetched_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()
        return len(rows)

    def get_item(self, item_id: str) -> Item | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM items WHERE id = ?", (item_id,)).fetchone()
        return Item.model_validate_json(row[0]) if row else None

    def get_items(self, ids: Iterable[str]) -> list[Item]:
        out: list[Item] = []
        for i in ids:
            it = self.get_item(i)
            if it is not None:
                out.append(it)
        return out

    def thread_items(self, thread_id: str) -> list[Item]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM items WHERE thread_id = ? AND kind = 'comment'", (thread_id,)
            ).fetchall()
        return [Item.model_validate_json(r[0]) for r in rows]

    # -- searches ------------------------------------------------------------
    def get_search(self, key: str) -> list[str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT ids, fetched_at FROM searches WHERE key = ?", (key,)
            ).fetchone()
        if not row or time.time() - row[1] > SEARCH_TTL:
            return None
        ids: list[str] = json.loads(row[0])
        return ids

    def put_search(self, key: str, ids: list[str]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO searches(key, ids, fetched_at) VALUES (?, ?, ?)",
                (key, json.dumps(ids), time.time()),
            )
            self._conn.commit()

    # -- threads -------------------------------------------------------------
    def thread_done(self, thread_id: str, max_comments: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT max_comments FROM threads_done WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return bool(row) and int(row[0]) >= max_comments

    def mark_thread_done(self, thread_id: str, max_comments: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO threads_done(thread_id, max_comments, fetched_at) "
                "VALUES (?, ?, ?)",
                (thread_id, max_comments, time.time()),
            )
            self._conn.commit()

    # -- communities ---------------------------------------------------------
    def get_community(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data, checked_at FROM communities WHERE key = ?", (key,)
            ).fetchone()
        if not row or time.time() - row[1] > COMMUNITY_TTL:
            return None
        data: dict[str, Any] = json.loads(row[0])
        return data

    def put_community(self, key: str, data: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO communities(key, data, checked_at) VALUES (?, ?, ?)",
                (key, json.dumps(data), time.time()),
            )
            self._conn.commit()

    # -- LLM responses ---------------------------------------------------------
    def get_llm(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT response FROM llm WHERE key = ?", (key,)).fetchone()
        if not row:
            return None
        data: dict[str, Any] = json.loads(row[0])
        return data

    def put_llm(self, key: str, model: str, response: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm(key, model, response, created_at) VALUES (?, ?, ?, ?)",
                (key, model, json.dumps(response), time.time()),
            )
            self._conn.commit()

    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        with self._lock:
            for table in ("items", "searches", "threads_done", "communities", "llm"):
                out[table] = int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return out
