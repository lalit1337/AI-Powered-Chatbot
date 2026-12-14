"""
database.py
-----------
SQLite helpers for storing user interaction logs.
"""

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "chatbot.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(get_conn()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_logs (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id   TEXT NOT NULL,
                timestamp    TEXT NOT NULL,
                user_message TEXT NOT NULL,
                bot_reply    TEXT NOT NULL,
                intent       TEXT NOT NULL,
                confidence   REAL NOT NULL
            )
            """
        )
        conn.commit()


def log_chat(session_id, user_message, bot_reply, intent, confidence):
    with closing(get_conn()) as conn:
        conn.execute(
            """
            INSERT INTO chat_logs (session_id, timestamp, user_message, bot_reply, intent, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                user_message,
                bot_reply,
                intent,
                confidence,
            ),
        )
        conn.commit()


def get_logs(limit=200):
    with closing(get_conn()) as conn:
        rows = conn.execute(
            "SELECT * FROM chat_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_stats():
    with closing(get_conn()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM chat_logs").fetchone()[0]
        sessions = conn.execute(
            "SELECT COUNT(DISTINCT session_id) FROM chat_logs"
        ).fetchone()[0]
        avg_conf = conn.execute("SELECT AVG(confidence) FROM chat_logs").fetchone()[0]
        fallbacks = conn.execute(
            "SELECT COUNT(*) FROM chat_logs WHERE intent = 'fallback'"
        ).fetchone()[0]
        top = conn.execute(
            """
            SELECT intent, COUNT(*) AS count FROM chat_logs
            GROUP BY intent ORDER BY count DESC LIMIT 5
            """
        ).fetchall()

    return {
        "total_messages": total,
        "unique_sessions": sessions,
        "avg_confidence": round(avg_conf, 2) if avg_conf is not None else 0,
        "fallback_count": fallbacks,
        "top_intents": [dict(r) for r in top],
    }
