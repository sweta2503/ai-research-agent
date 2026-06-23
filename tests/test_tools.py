"""Unit tests for agent/tools.py — uses a temp-file SQLite DB, no API calls."""

import os
import pytest


@pytest.fixture(autouse=True)
def fresh_db(tmp_path):
    """Each test gets its own SQLite file so connections don't share state."""
    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    from agent.tools import reset_database
    reset_database()
    yield


from agent.tools import (
    get_all_articles,
    get_article_count,
    init_database,
    reset_database,
    save_article,
    url_exists,
)

SAMPLE = {
    "url": "https://example.com/article-1",
    "title": "LangGraph Loop Engineering",
    "source": "example.com",
    "relevance_score": 9.0,
    "summary": "This article explains loop engineering with LangGraph.",
    "key_insight": "Loop engineering removes the human from the agent loop.",
    "topic": "AI agents LangGraph",
    "saved_at": "2026-06-21T10:00:00",
}


# ── init_database ────────────────────────────────────────────────────────────

class TestInitDatabase:
    def test_creates_table(self):
        init_database()
        assert get_article_count() == 0

    def test_idempotent(self):
        init_database()
        init_database()
        assert get_article_count() == 0


# ── save_article and url_exists ──────────────────────────────────────────────

class TestSaveArticle:
    def test_saves_new_article(self):
        result = save_article(**SAMPLE)
        assert result is True
        assert get_article_count() == 1

    def test_ignores_duplicate_url(self):
        save_article(**SAMPLE)
        result = save_article(**SAMPLE)
        assert result is False
        assert get_article_count() == 1

    def test_url_exists_true(self):
        save_article(**SAMPLE)
        assert url_exists(SAMPLE["url"]) is True

    def test_url_exists_false(self):
        assert url_exists("https://example.com/not-saved") is False


# ── get_all_articles ─────────────────────────────────────────────────────────

class TestGetAllArticles:
    def test_returns_empty_list_initially(self):
        assert get_all_articles() == []

    def test_returns_saved_article(self):
        save_article(**SAMPLE)
        articles = get_all_articles()
        assert len(articles) == 1
        assert articles[0]["title"] == SAMPLE["title"]

    def test_filters_by_topic(self):
        save_article(**SAMPLE)
        second = {**SAMPLE, "url": "https://example.com/2", "topic": "Python"}
        save_article(**second)

        ai_articles = get_all_articles(topic="AI agents LangGraph")
        assert len(ai_articles) == 1

        python_articles = get_all_articles(topic="Python")
        assert len(python_articles) == 1

    def test_sorted_by_relevance_descending(self):
        save_article(**SAMPLE)  # score 9.0
        low = {**SAMPLE, "url": "https://example.com/low", "relevance_score": 6.0}
        save_article(**low)

        articles = get_all_articles()
        assert articles[0]["relevance_score"] >= articles[1]["relevance_score"]

    def test_respects_limit(self):
        for i in range(5):
            save_article(**{**SAMPLE, "url": f"https://example.com/{i}"})
        assert len(get_all_articles(limit=3)) == 3


# ── get_article_count ────────────────────────────────────────────────────────

class TestGetArticleCount:
    def test_zero_initially(self):
        assert get_article_count() == 0

    def test_increments_on_save(self):
        save_article(**SAMPLE)
        assert get_article_count() == 1

    def test_topic_filter(self):
        save_article(**SAMPLE)
        save_article(**{**SAMPLE, "url": "https://x.com/2", "topic": "other"})
        assert get_article_count(topic="AI agents LangGraph") == 1
        assert get_article_count(topic="other") == 1
        assert get_article_count() == 2
