"""
Lightweight SQLite-based query tracer — a local alternative to Langfuse.
Every request is logged to traces.db and viewable at /traces in the UI.
"""
import json
import sqlite3
from pathlib import Path

DB_PATH = Path("traces.db")


def _conn() -> sqlite3.Connection:
    # row_factory lets us access columns by name (row["question"]) instead of index
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the traces table if it doesn't exist (called once at server startup)."""
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS traces (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                ts          TEXT    DEFAULT (datetime('now', 'localtime')),
                question    TEXT    NOT NULL,
                route       TEXT    NOT NULL,
                answer      TEXT    NOT NULL,
                sources     TEXT    NOT NULL,  -- stored as JSON array
                duration_ms INTEGER NOT NULL
            )
        """)


def log_trace(question: str, route: str, answer: str, sources: list, duration_ms: int) -> None:
    with _conn() as conn:
        conn.execute(
            "INSERT INTO traces (question, route, answer, sources, duration_ms) VALUES (?, ?, ?, ?, ?)",
            (question, route, answer, json.dumps(sources, ensure_ascii=False), duration_ms),
        )


def get_traces(limit: int = 100) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, ts, question, route, answer, sources, duration_ms FROM traces ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        try:
            d["sources"] = json.loads(d["sources"])
        except Exception:
            d["sources"] = []
        result.append(d)
    return result
