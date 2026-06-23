"""SQLite operations, Tavily web search, and plan.md task management."""

import logging
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, List, Optional, Tuple

from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

logger = logging.getLogger(__name__)

SQLITE_PATH = os.getenv("SQLITE_PATH", "data/research.db")
SEARCH_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", "5"))


# ── SQLite ────────────────────────────────────────────────────────────────────

@contextmanager
def _connect() -> Generator[sqlite3.Connection, None, None]:
    path = os.getenv("SQLITE_PATH", SQLITE_PATH)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_database() -> None:
    """Create tables if they do not exist."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS articles (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                url             TEXT UNIQUE NOT NULL,
                title           TEXT NOT NULL,
                source          TEXT NOT NULL,
                relevance_score REAL NOT NULL,
                summary         TEXT NOT NULL,
                key_insight     TEXT NOT NULL,
                topic           TEXT NOT NULL,
                saved_at        TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cost_log (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration     INTEGER NOT NULL,
                topic         TEXT NOT NULL,
                input_tokens  INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_usd      REAL NOT NULL,
                articles_saved INTEGER NOT NULL,
                logged_at     TEXT NOT NULL
            )
        """)
        conn.commit()


def url_exists(url: str) -> bool:
    with _connect() as conn:
        row = conn.execute("SELECT 1 FROM articles WHERE url = ?", (url,)).fetchone()
        return row is not None


def save_article(
    url: str, title: str, source: str, relevance_score: float,
    summary: str, key_insight: str, topic: str, saved_at: str,
) -> bool:
    try:
        with _connect() as conn:
            cursor = conn.execute(
                """INSERT OR IGNORE INTO articles
                   (url, title, source, relevance_score, summary, key_insight, topic, saved_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (url, title, source, relevance_score, summary, key_insight, topic, saved_at),
            )
            conn.commit()
            return cursor.rowcount == 1
    except sqlite3.Error as exc:
        logger.error("Failed to save article %s: %s", url, exc)
        return False


def log_iteration_cost(
    iteration: int, topic: str,
    input_tokens: int, output_tokens: int,
    cost_usd: float, articles_saved: int,
    logged_at: str,
) -> None:
    try:
        with _connect() as conn:
            conn.execute(
                """INSERT INTO cost_log
                   (iteration, topic, input_tokens, output_tokens, cost_usd, articles_saved, logged_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (iteration, topic, input_tokens, output_tokens, cost_usd, articles_saved, logged_at),
            )
            conn.commit()
    except sqlite3.Error as exc:
        logger.error("Failed to log cost: %s", exc)


def get_cost_summary(topic: Optional[str] = None) -> dict:
    with _connect() as conn:
        if topic:
            rows = conn.execute(
                "SELECT * FROM cost_log WHERE topic = ? ORDER BY iteration", (topic,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM cost_log ORDER BY iteration").fetchall()

        rows = [dict(r) for r in rows]
        if not rows:
            return {"iterations": 0, "total_input_tokens": 0, "total_output_tokens": 0,
                    "total_cost_usd": 0.0, "total_articles_saved": 0, "rows": []}
        return {
            "iterations": len(rows),
            "total_input_tokens": sum(r["input_tokens"] for r in rows),
            "total_output_tokens": sum(r["output_tokens"] for r in rows),
            "total_cost_usd": sum(r["cost_usd"] for r in rows),
            "total_articles_saved": sum(r["articles_saved"] for r in rows),
            "rows": rows,
        }


def get_all_articles(topic: Optional[str] = None, limit: int = 100) -> List[dict]:
    with _connect() as conn:
        if topic:
            rows = conn.execute(
                """SELECT * FROM articles WHERE topic = ?
                   ORDER BY relevance_score DESC, saved_at DESC LIMIT ?""",
                (topic, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM articles ORDER BY relevance_score DESC, saved_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def get_article_count(topic: Optional[str] = None) -> int:
    with _connect() as conn:
        if topic:
            row = conn.execute(
                "SELECT COUNT(*) FROM articles WHERE topic = ?", (topic,)
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) FROM articles").fetchone()
        return row[0]


def reset_database() -> None:
    with _connect() as conn:
        conn.execute("DROP TABLE IF EXISTS articles")
        conn.execute("DROP TABLE IF EXISTS cost_log")
        conn.commit()
    init_database()


# ── Tavily web search ─────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def search_web(topic: str, max_results: int = SEARCH_MAX_RESULTS) -> List[dict]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY", ""))
    response = client.search(
        query=f"{topic} latest 2026",
        search_depth="basic",
        max_results=max_results,
        include_answer=False,
    )
    articles = []
    for result in response.get("results", []):
        url = result.get("url", "")
        articles.append({
            "title": result.get("title", "Untitled"),
            "url": url,
            "content": result.get("content", "")[:1000],
            "published_date": result.get("published_date"),
            "source": url.split("/")[2] if url.startswith("http") else "unknown",
        })
    return articles


# ── plan.md task management ───────────────────────────────────────────────────

def get_pending_tasks(plan_path: str = "plan.md") -> List[str]:
    """Return list of unchecked tasks from plan.md."""
    path = Path(plan_path)
    if not path.exists():
        return []
    tasks = []
    for line in path.read_text().splitlines():
        if line.strip().startswith("- [ ]"):
            task = line.strip().removeprefix("- [ ]").strip()
            tasks.append(task)
    return tasks


def mark_task_complete(task: str, plan_path: str = "plan.md") -> None:
    """Mark a task as complete in plan.md."""
    path = Path(plan_path)
    if not path.exists():
        return
    content = path.read_text()
    updated = content.replace(f"- [ ] {task}", f"- [x] {task}", 1)
    path.write_text(updated)


def get_all_tasks(plan_path: str = "plan.md") -> Tuple[List[str], List[str]]:
    """Return (pending_tasks, completed_tasks)."""
    path = Path(plan_path)
    if not path.exists():
        return [], []
    pending, completed = [], []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("- [ ]"):
            pending.append(stripped.removeprefix("- [ ]").strip())
        elif stripped.startswith("- [x]"):
            completed.append(stripped.removeprefix("- [x]").strip())
    return pending, completed
