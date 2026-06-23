"""All LLM prompts as constants."""

SCORE_RELEVANCE_PROMPT = """You are a research assistant scoring article relevance.

Topic being researched: {topic}

Article:
Title: {title}
Source: {source}
Content (excerpt): {content}

Return ONLY this JSON, no markdown, no explanation:
{{"relevance_score": <float 0.0 to 10.0>, "reasoning": "<one sentence why>"}}

Scoring guide:
- 9-10: Directly about the topic, fresh insight or announcement
- 7-8: Closely related, very useful context
- 5-6: Tangentially related, some value
- 0-4: Not relevant to the topic"""

SUMMARIZE_ARTICLE_PROMPT = """You are a research assistant creating concise, useful summaries.

Topic being researched: {topic}

Article:
Title: {title}
Source: {source}
Content: {content}

Return ONLY this JSON, no markdown, no explanation:
{{"summary": "<exactly 2 sentences: what this article says and why it matters>", "key_insight": "<the single most important takeaway in under 15 words>"}}"""
