"""LangGraph agent: search → score → deduplicate → summarize → save."""

import json
import logging
import os
from datetime import datetime
from typing import List

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, StateGraph

from agent.cost import extract_usage
from agent.models import Article, AgentState, ArticleSummary, ScoredArticle
from agent.prompts import SCORE_RELEVANCE_PROMPT, SUMMARIZE_ARTICLE_PROMPT
from agent.tools import save_article, search_web, url_exists

load_dotenv()

logger = logging.getLogger(__name__)
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "6.0"))

HAIKU_MODEL = "claude-haiku-4-5-20251001"
SONNET_MODEL = "claude-sonnet-4-6"


def _make_fast() -> ChatAnthropic:
    """Haiku — fast inference, low cost. Used for scoring (high volume)."""
    return ChatAnthropic(model=HAIKU_MODEL, temperature=0)


def _make_claude() -> ChatAnthropic:
    """Sonnet — reasoning model. Used for summarisation."""
    return ChatAnthropic(model=SONNET_MODEL, temperature=0)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1].lstrip("json").strip() if len(parts) > 1 else text
    return json.loads(text)


def _add_tokens(state: AgentState, usage, model: str) -> dict:
    """Extract token usage from LLM response and accumulate into state."""
    token_usage = extract_usage(usage, model)
    if token_usage:
        from agent.cost import _PRICING
        pricing = _PRICING.get(model, {"input": 0.0, "output": 0.0})
        cost = (
            token_usage.input_tokens * pricing["input"]
            + token_usage.output_tokens * pricing["output"]
        ) / 1_000_000
        return {
            "iteration_input_tokens": state.get("iteration_input_tokens", 0) + token_usage.input_tokens,
            "iteration_output_tokens": state.get("iteration_output_tokens", 0) + token_usage.output_tokens,
            "iteration_cost_usd": state.get("iteration_cost_usd", 0.0) + cost,
        }
    return {}


# ── Node 1 — search the web ───────────────────────────────────────────────────

def search_web_node(state: AgentState) -> dict:
    log = f"[iter {state['iteration']}] Searching: '{state['topic']}'"
    logger.info(log)
    results = search_web(state["topic"])
    articles = [Article(**r) for r in results]
    return {"raw_articles": articles, "articles_found": len(articles), "loop_log": [log]}


# ── Node 2 — score relevance (Haiku — fast, cheap) ───────────────────────────

def score_relevance_node(state: AgentState) -> dict:
    llm = _make_fast()
    scored: List[ScoredArticle] = []
    token_updates: dict = {}

    for article in state["raw_articles"]:
        try:
            prompt = SCORE_RELEVANCE_PROMPT.format(
                topic=state["topic"],
                title=article.title,
                source=article.source,
                content=article.content[:500],
            )
            response = llm.invoke(prompt)
            data = _parse_json(response.content)
            scored.append(ScoredArticle(
                **article.model_dump(),
                relevance_score=float(data["relevance_score"]),
                reasoning=data.get("reasoning", ""),
            ))
            usage_delta = _add_tokens(
                {**state, **token_updates}, response, HAIKU_MODEL
            )
            for k, v in usage_delta.items():
                token_updates[k] = v
        except Exception as exc:
            logger.warning("Scoring failed for '%s': %s", article.title, exc)
            scored.append(ScoredArticle(
                **article.model_dump(),
                relevance_score=5.0,
                reasoning="Score unavailable — defaulting to 5.0",
            ))

    log = f"[iter {state['iteration']}] Scored {len(scored)} articles"
    return {"scored_articles": scored, "loop_log": [log], **token_updates}


# ── Node 3 — deduplicate ──────────────────────────────────────────────────────

def deduplicate_node(state: AgentState) -> dict:
    new = [
        a for a in state["scored_articles"]
        if a.relevance_score >= RELEVANCE_THRESHOLD and not url_exists(a.url)
    ]
    dropped = len(state["scored_articles"]) - len(new)
    log = (
        f"[iter {state['iteration']}] {len(new)} new articles "
        f"(threshold={RELEVANCE_THRESHOLD}, dropped {dropped} low/duplicate)"
    )
    return {"new_articles": new, "loop_log": [log]}


# ── Node 4 — summarise (Sonnet — reasoning) ───────────────────────────────────

def summarize_node(state: AgentState) -> dict:
    if not state["new_articles"]:
        log = f"[iter {state['iteration']}] Nothing new to summarize"
        return {"summaries": [], "loop_log": [log]}

    llm = _make_claude()
    summaries: List[ArticleSummary] = []
    token_updates: dict = {}

    for article in state["new_articles"]:
        try:
            prompt = SUMMARIZE_ARTICLE_PROMPT.format(
                topic=state["topic"],
                title=article.title,
                source=article.source,
                content=article.content,
            )
            response = llm.invoke(prompt)
            data = _parse_json(response.content)
            summaries.append(ArticleSummary(
                title=article.title,
                url=article.url,
                source=article.source,
                relevance_score=article.relevance_score,
                summary=data["summary"],
                key_insight=data["key_insight"],
                saved_at=datetime.now().isoformat(),
            ))
            usage_delta = _add_tokens(
                {**state, **token_updates}, response, SONNET_MODEL
            )
            for k, v in usage_delta.items():
                token_updates[k] = v
        except Exception as exc:
            logger.warning("Summary failed for '%s': %s", article.title, exc)

    log = f"[iter {state['iteration']}] Summarized {len(summaries)} articles"
    return {"summaries": summaries, "loop_log": [log], **token_updates}


# ── Node 5 — save to SQLite ───────────────────────────────────────────────────

def save_articles_node(state: AgentState) -> dict:
    saved = 0
    for summary in state["summaries"]:
        ok = save_article(
            url=summary.url, title=summary.title, source=summary.source,
            relevance_score=summary.relevance_score, summary=summary.summary,
            key_insight=summary.key_insight, topic=state["topic"],
            saved_at=summary.saved_at,
        )
        if ok:
            saved += 1
    log = f"[iter {state['iteration']}] Saved {saved} articles | Tokens: {state.get('iteration_input_tokens',0)+state.get('iteration_output_tokens',0)} | Cost: ${state.get('iteration_cost_usd',0.0):.4f}"
    return {"articles_saved": saved, "loop_log": [log]}


# ── Graph assembly ────────────────────────────────────────────────────────────

def create_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("search_web", search_web_node)
    graph.add_node("score_relevance", score_relevance_node)
    graph.add_node("deduplicate", deduplicate_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("save_articles", save_articles_node)

    graph.set_entry_point("search_web")
    graph.add_edge("search_web", "score_relevance")
    graph.add_edge("score_relevance", "deduplicate")
    graph.add_edge("deduplicate", "summarize")
    graph.add_edge("summarize", "save_articles")
    graph.add_edge("save_articles", END)

    return graph.compile()
