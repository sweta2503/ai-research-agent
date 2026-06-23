"""
Integration tests for the LangGraph research agent.
All LLM calls and Tavily search are mocked — no API keys required.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

os.environ["GROQ_API_KEY"] = "test"
os.environ["ANTHROPIC_API_KEY"] = "test"
os.environ["TAVILY_API_KEY"] = "test"


@pytest.fixture(autouse=True)
def fresh_db(tmp_path):
    os.environ["SQLITE_PATH"] = str(tmp_path / "test.db")
    from agent.tools import reset_database
    reset_database()
    yield


from agent.graph import (
    create_agent_graph,
    deduplicate_node,
    save_articles_node,
    score_relevance_node,
    search_web_node,
    summarize_node,
)
from agent.models import AgentState, Article, ArticleSummary, ScoredArticle
from agent.tools import save_article


def _base_state(**overrides) -> AgentState:
    defaults: AgentState = {
        "topic": "AI agents LangGraph",
        "iteration": 1,
        "raw_articles": [],
        "scored_articles": [],
        "new_articles": [],
        "summaries": [],
        "loop_log": [],
        "articles_found": 0,
        "articles_saved": 0,
        "iteration_input_tokens": 0,
        "iteration_output_tokens": 0,
        "iteration_cost_usd": 0.0,
    }
    return {**defaults, **overrides}


def _llm_msg(content: str) -> MagicMock:
    msg = MagicMock()
    msg.content = content
    msg.usage_metadata = {"input_tokens": 10, "output_tokens": 20}
    return msg


def _sample_article(**overrides) -> Article:
    defaults = {
        "title": "LangGraph Loop Engineering Guide",
        "url": "https://example.com/langgraph-loop",
        "content": "LangGraph enables loop engineering for autonomous agents.",
        "source": "example.com",
        "published_date": "2026-06-21",
    }
    return Article(**{**defaults, **overrides})


# ── search_web_node ───────────────────────────────────────────────────────────

class TestSearchWebNode:
    @patch("agent.graph.search_web")
    def test_populates_raw_articles(self, mock_search):
        mock_search.return_value = [
            {
                "title": "Test Article",
                "url": "https://example.com/test",
                "content": "Content here.",
                "source": "example.com",
                "published_date": None,
            }
        ]
        result = search_web_node(_base_state())
        assert len(result["raw_articles"]) == 1
        assert result["articles_found"] == 1
        assert len(result["loop_log"]) == 1

    @patch("agent.graph.search_web")
    def test_empty_search_returns_empty(self, mock_search):
        mock_search.return_value = []
        result = search_web_node(_base_state())
        assert result["raw_articles"] == []
        assert result["articles_found"] == 0


# ── score_relevance_node ──────────────────────────────────────────────────────

class TestScoreRelevanceNode:
    @patch("agent.graph._make_fast")
    def test_scores_articles(self, mock_fast_cls):
        mock_fast_cls.return_value.invoke.return_value = _llm_msg(
            '{"relevance_score": 8.5, "reasoning": "Directly about the topic."}'
        )
        article = _sample_article()
        result = score_relevance_node(_base_state(raw_articles=[article]))
        assert len(result["scored_articles"]) == 1
        assert result["scored_articles"][0].relevance_score == 8.5

    @patch("agent.graph._make_fast")
    def test_falls_back_on_bad_json(self, mock_fast_cls):
        mock_fast_cls.return_value.invoke.return_value = _llm_msg("not json at all")
        article = _sample_article()
        result = score_relevance_node(_base_state(raw_articles=[article]))
        assert result["scored_articles"][0].relevance_score == 5.0

    @patch("agent.graph._make_fast")
    def test_strips_markdown_fences(self, mock_fast_cls):
        mock_fast_cls.return_value.invoke.return_value = _llm_msg(
            '```json\n{"relevance_score": 7.0, "reasoning": "Good."}\n```'
        )
        article = _sample_article()
        result = score_relevance_node(_base_state(raw_articles=[article]))
        assert result["scored_articles"][0].relevance_score == 7.0

    @patch("agent.graph._make_fast")
    def test_accumulates_token_usage(self, mock_fast_cls):
        mock_fast_cls.return_value.invoke.return_value = _llm_msg(
            '{"relevance_score": 8.0, "reasoning": "Relevant."}'
        )
        article = _sample_article()
        result = score_relevance_node(_base_state(raw_articles=[article]))
        assert result.get("iteration_input_tokens", 0) > 0


# ── deduplicate_node ──────────────────────────────────────────────────────────

class TestDeduplicateNode:
    def test_keeps_new_high_relevance_articles(self):
        article = ScoredArticle(
            title="New Article", url="https://example.com/new",
            content="Content.", source="example.com",
            relevance_score=8.0, reasoning="Relevant.",
        )
        result = deduplicate_node(_base_state(scored_articles=[article]))
        assert len(result["new_articles"]) == 1

    def test_drops_low_relevance(self):
        article = ScoredArticle(
            title="Low Article", url="https://example.com/low",
            content="Content.", source="example.com",
            relevance_score=3.0, reasoning="Not relevant.",
        )
        result = deduplicate_node(_base_state(scored_articles=[article]))
        assert len(result["new_articles"]) == 0

    def test_drops_already_saved_url(self):
        save_article(
            url="https://example.com/existing",
            title="Old", source="example.com", relevance_score=9.0,
            summary="s", key_insight="k", topic="AI agents LangGraph",
            saved_at="2026-06-21T00:00:00",
        )
        article = ScoredArticle(
            title="Old Article", url="https://example.com/existing",
            content="Content.", source="example.com",
            relevance_score=9.0, reasoning="Relevant.",
        )
        result = deduplicate_node(_base_state(scored_articles=[article]))
        assert len(result["new_articles"]) == 0


# ── summarize_node ────────────────────────────────────────────────────────────

class TestSummarizeNode:
    @patch("agent.graph._make_claude")
    def test_generates_summary(self, mock_claude_cls):
        mock_claude_cls.return_value.invoke.return_value = _llm_msg(
            '{"summary": "This article covers loop engineering.", "key_insight": "Loops replace manual prompting."}'
        )
        article = ScoredArticle(
            title="Loop Engineering", url="https://example.com/loop",
            content="Content.", source="example.com",
            relevance_score=9.0, reasoning="Highly relevant.",
        )
        result = summarize_node(_base_state(new_articles=[article]))
        assert len(result["summaries"]) == 1
        assert "loop engineering" in result["summaries"][0].summary.lower()

    def test_returns_empty_when_no_new_articles(self):
        result = summarize_node(_base_state(new_articles=[]))
        assert result["summaries"] == []


# ── save_articles_node ────────────────────────────────────────────────────────

class TestSaveArticlesNode:
    def test_saves_summaries_to_db(self):
        summary = ArticleSummary(
            title="Loop Engineering", url="https://example.com/loop",
            source="example.com", relevance_score=9.0,
            summary="Article summary.", key_insight="Key insight here.",
            saved_at="2026-06-21T10:00:00",
        )
        result = save_articles_node(_base_state(summaries=[summary]))
        assert result["articles_saved"] == 1

    def test_does_not_save_duplicate(self):
        summary = ArticleSummary(
            title="Loop Engineering", url="https://example.com/loop",
            source="example.com", relevance_score=9.0,
            summary="Article summary.", key_insight="Key insight here.",
            saved_at="2026-06-21T10:00:00",
        )
        save_articles_node(_base_state(summaries=[summary]))
        result = save_articles_node(_base_state(summaries=[summary]))
        assert result["articles_saved"] == 0


# ── full graph integration ────────────────────────────────────────────────────

class TestFullGraph:
    @patch("agent.graph._make_claude")
    @patch("agent.graph._make_fast")
    @patch("agent.graph.search_web")
    def test_graph_runs_end_to_end(self, mock_search, mock_fast_cls, mock_claude_cls):
        mock_search.return_value = [
            {
                "title": "LangGraph Loop Engineering",
                "url": "https://example.com/loop-eng",
                "content": "LangGraph makes loop engineering easy for AI agents.",
                "source": "example.com",
                "published_date": "2026-06-21",
            }
        ]
        mock_fast_cls.return_value.invoke.return_value = _llm_msg(
            '{"relevance_score": 9.0, "reasoning": "Directly about the topic."}'
        )
        mock_claude_cls.return_value.invoke.return_value = _llm_msg(
            '{"summary": "LangGraph enables loop engineering.", "key_insight": "Loops replace manual prompts."}'
        )

        graph = create_agent_graph()
        result = graph.invoke(_base_state())

        assert result["articles_found"] == 1
        assert result["articles_saved"] == 1
        assert len(result["summaries"]) == 1
        assert len(result["loop_log"]) >= 4

    @patch("agent.graph._make_claude")
    @patch("agent.graph._make_fast")
    @patch("agent.graph.search_web")
    def test_low_relevance_articles_not_saved(self, mock_search, mock_fast_cls, mock_claude_cls):
        mock_search.return_value = [
            {
                "title": "Unrelated Article",
                "url": "https://example.com/unrelated",
                "content": "This is about cooking recipes.",
                "source": "example.com",
                "published_date": None,
            }
        ]
        mock_fast_cls.return_value.invoke.return_value = _llm_msg(
            '{"relevance_score": 2.0, "reasoning": "Not related to AI agents."}'
        )

        graph = create_agent_graph()
        result = graph.invoke(_base_state())

        assert result["articles_found"] == 1
        assert result["articles_saved"] == 0
        mock_claude_cls.return_value.invoke.assert_not_called()
