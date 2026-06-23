"""Pydantic models and LangGraph state schema for the AI Research Agent."""

import operator
from typing import Annotated, List, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Article(BaseModel):
    title: str
    url: str
    content: str
    published_date: Optional[str] = None
    source: str


class ScoredArticle(BaseModel):
    title: str
    url: str
    content: str
    published_date: Optional[str] = None
    source: str
    relevance_score: float = Field(ge=0.0, le=10.0)
    reasoning: str


class ArticleSummary(BaseModel):
    title: str
    url: str
    source: str
    relevance_score: float
    summary: str
    key_insight: str
    saved_at: str


class IterationCost(BaseModel):
    """Token usage and cost for a single graph invocation."""
    iteration: int
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    articles_saved: int = 0


class AgentState(TypedDict):
    topic: str
    iteration: int
    raw_articles: List[Article]
    scored_articles: List[ScoredArticle]
    new_articles: List[ScoredArticle]
    summaries: List[ArticleSummary]
    loop_log: Annotated[List[str], operator.add]
    articles_found: int
    articles_saved: int
    # token tracking — accumulates across the graph run
    iteration_input_tokens: int
    iteration_output_tokens: int
    iteration_cost_usd: float
