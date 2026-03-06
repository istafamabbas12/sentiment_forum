"""
storage.py — SQLite persistence layer with aggregation queries.

Design for scale
────────────────
• SQLite in WAL mode for concurrent read/write (fine up to ~50k writes/sec).
• Schema uses indexes on thread_id, topic, and timestamp for fast rollups.
• All queries are parameterised — no SQL injection.
• The same API signature works if you swap sqlite3 for asyncpg / psycopg2
  pointed at Postgres — just change the connection factory.
"""

from __future__ import annotations

import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import DB_PATH


# ─────────────────────────────────────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────────────────────────────────────

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS posts (
    id          TEXT PRIMARY KEY,
    thread_id   TEXT NOT NULL,
    author      TEXT NOT NULL,
    text        TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    topic       TEXT NOT NULL,
    parent_id   TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_posts_thread   ON posts(thread_id);
CREATE INDEX IF NOT EXISTS idx_posts_topic    ON posts(topic);
CREATE INDEX IF NOT EXISTS idx_posts_ts       ON posts(timestamp);

CREATE TABLE IF NOT EXISTS sentiment_results (
    post_id         TEXT PRIMARY KEY REFERENCES posts(id),
    label           TEXT NOT NULL,       -- positive / negative / neutral
    compound_score  REAL NOT NULL,
    lexicon_score   REAL NOT NULL,
    ml_score        REAL NOT NULL,
    confidence      REAL NOT NULL,
    analyzed_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sr_label ON sentiment_results(label);
CREATE INDEX IF NOT EXISTS idx_sr_ts    ON sentiment_results(analyzed_at);
"""


# ─────────────────────────────────────────────────────────────────────────────
# Connection manager
# ─────────────────────────────────────────────────────────────────────────────

class StorageBackend:
    """SQLite wrapper with connection pooling (one conn per instance)."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._ensure_schema()

    # ── Connection management ─────────────────────────────────────────────

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        return self._conn

    def _ensure_schema(self):
        conn = self._get_conn()
        conn.executescript(_SCHEMA_SQL)
        conn.commit()

    @contextmanager
    def transaction(self):
        """Context manager for explicit transactions."""
        conn = self._get_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── Write operations ──────────────────────────────────────────────────

    def save_post(self, post_dict: dict):
        """Insert or replace a single post."""
        conn = self._get_conn()
        conn.execute(
            """INSERT OR REPLACE INTO posts
               (id, thread_id, author, text, timestamp, topic, parent_id)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                post_dict["id"], post_dict["thread_id"], post_dict["author"],
                post_dict["text"], post_dict["timestamp"], post_dict["topic"],
                post_dict.get("parent_id", ""),
            ),
        )
        conn.commit()

    def save_posts_batch(self, posts: List[dict]):
        """Bulk insert posts — much faster than single inserts."""
        conn = self._get_conn()
        conn.executemany(
            """INSERT OR REPLACE INTO posts
               (id, thread_id, author, text, timestamp, topic, parent_id)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (p["id"], p["thread_id"], p["author"], p["text"],
                 p["timestamp"], p["topic"], p.get("parent_id", ""))
                for p in posts
            ],
        )
        conn.commit()

    def save_result(self, post_id: str, result_dict: dict):
        """Store a single sentiment analysis result."""
        conn = self._get_conn()
        conn.execute(
            """INSERT OR REPLACE INTO sentiment_results
               (post_id, label, compound_score, lexicon_score, ml_score,
                confidence, analyzed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                post_id,
                result_dict["label"],
                result_dict["compound_score"],
                result_dict["lexicon_score"],
                result_dict["ml_score"],
                result_dict["confidence"],
                datetime.utcnow().isoformat(),
            ),
        )
        conn.commit()

    def save_results_batch(self, results: List[Tuple[str, dict]]):
        """Bulk insert sentiment results.  Each item is (post_id, result_dict)."""
        ts = datetime.utcnow().isoformat()
        conn = self._get_conn()
        conn.executemany(
            """INSERT OR REPLACE INTO sentiment_results
               (post_id, label, compound_score, lexicon_score, ml_score,
                confidence, analyzed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (pid, r["label"], r["compound_score"], r["lexicon_score"],
                 r["ml_score"], r["confidence"], ts)
                for pid, r in results
            ],
        )
        conn.commit()

    # ── Read operations ───────────────────────────────────────────────────

    def get_sentiment_distribution(self) -> Dict[str, int]:
        """Count of posts per sentiment label."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT label, COUNT(*) as cnt FROM sentiment_results GROUP BY label"
        ).fetchall()
        return {r["label"]: r["cnt"] for r in rows}

    def get_thread_sentiment(self, thread_id: str) -> Dict[str, Any]:
        """Aggregate sentiment stats for a thread."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT sr.label, sr.compound_score, sr.confidence,
                      p.author, p.text, p.timestamp
               FROM sentiment_results sr
               JOIN posts p ON sr.post_id = p.id
               WHERE p.thread_id = ?
               ORDER BY p.timestamp""",
            (thread_id,),
        ).fetchall()

        if not rows:
            return {"thread_id": thread_id, "posts": [], "avg_score": 0}

        posts_data = [dict(r) for r in rows]
        avg_score = sum(r["compound_score"] for r in rows) / len(rows)
        label_counts = {}
        for r in rows:
            label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1

        return {
            "thread_id": thread_id,
            "post_count": len(rows),
            "avg_score": round(avg_score, 4),
            "label_distribution": label_counts,
            "posts": posts_data,
        }

    def get_time_series(self, granularity: str = "hour") -> List[Dict[str, Any]]:
        """
        Sentiment over time, grouped by granularity.
        granularity: 'hour' | 'day'
        """
        if granularity == "day":
            time_expr = "SUBSTR(p.timestamp, 1, 10)"  # YYYY-MM-DD
        else:
            time_expr = "SUBSTR(p.timestamp, 1, 13)"   # YYYY-MM-DDTHH

        conn = self._get_conn()
        rows = conn.execute(
            f"""SELECT {time_expr} as period,
                       AVG(sr.compound_score) as avg_score,
                       COUNT(*) as post_count,
                       SUM(CASE WHEN sr.label='positive' THEN 1 ELSE 0 END) as positive,
                       SUM(CASE WHEN sr.label='negative' THEN 1 ELSE 0 END) as negative,
                       SUM(CASE WHEN sr.label='neutral'  THEN 1 ELSE 0 END) as neutral
                FROM sentiment_results sr
                JOIN posts p ON sr.post_id = p.id
                GROUP BY period
                ORDER BY period"""
        ).fetchall()
        return [dict(r) for r in rows]

    def get_topic_stats(self) -> List[Dict[str, Any]]:
        """Per-topic aggregated sentiment."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT p.topic,
                      COUNT(*) as post_count,
                      AVG(sr.compound_score) as avg_score,
                      SUM(CASE WHEN sr.label='positive' THEN 1 ELSE 0 END) as positive,
                      SUM(CASE WHEN sr.label='negative' THEN 1 ELSE 0 END) as negative,
                      SUM(CASE WHEN sr.label='neutral'  THEN 1 ELSE 0 END) as neutral
               FROM sentiment_results sr
               JOIN posts p ON sr.post_id = p.id
               GROUP BY p.topic
               ORDER BY avg_score DESC"""
        ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_posts(self, limit: int = 20, topic: str = None, label: str = None) -> List[Dict[str, Any]]:
        """Most recently analyzed posts with optional filtering."""
        conn = self._get_conn()
        query = """
            SELECT p.id, p.author, p.text, p.topic, p.thread_id, p.timestamp,
                   sr.label, sr.compound_score, sr.confidence
            FROM sentiment_results sr
            JOIN posts p ON sr.post_id = p.id
            WHERE 1=1
        """
        params = []
        if topic:
            query += " AND p.topic = ?"
            params.append(topic)
        if label:
            query += " AND sr.label = ?"
            params.append(label)
        
        query += " ORDER BY sr.analyzed_at DESC LIMIT ?"
        params.append(limit)
        
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def search_posts(self, text_query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Keyword search across post text."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT p.id, p.author, p.text, p.topic, p.thread_id, p.timestamp,
                      sr.label, sr.compound_score, sr.confidence
               FROM posts p
               JOIN sentiment_results sr ON p.id = sr.post_id
               WHERE p.text LIKE ?
               ORDER BY p.timestamp DESC
               LIMIT ?""",
            (f"%{text_query}%", limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_total_count(self) -> int:
        conn = self._get_conn()
        row = conn.execute("SELECT COUNT(*) as cnt FROM sentiment_results").fetchone()
        return row["cnt"] if row else 0


# ── Module-level default instance ────────────────────────────────────────────
_storage_singleton: StorageBackend | None = None


def get_storage() -> StorageBackend:
    global _storage_singleton
    if _storage_singleton is None:
        _storage_singleton = StorageBackend()
    return _storage_singleton
