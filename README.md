# AI Research Agent
**Agentic Data Lab — @agenticdatalab**

An AI agent that researches any topic for you, 24/7, without you prompting it once.

This is **loop engineering** in its simplest, most universal form: you give it a topic, you start it, and you walk away. It finds articles, scores them, summarises the best ones, and saves them — on repeat, every 30 seconds.

---

## What It Does

Every loop iteration:
1. **Searches** the web for your topic (Tavily free tier — 1,000 searches/month free)
2. **Scores** each result for relevance 0–10 (Groq / LLaMA 3.3 70B — fast, free)
3. **Deduplicates** — skips anything already saved
4. **Summarises** new articles in 2 sentences + one key insight (Claude Sonnet — reasoning)
5. **Saves** to SQLite
6. **Sleeps** 30 seconds, then does it all again

A Streamlit UI shows the live feed updating in real time.

---

## Demo

**Terminal 1 — start the loop:**
```bash
python main.py "AI agents LangGraph 2026"
```

**Terminal 2 — watch the live feed:**
```bash
streamlit run ui/app.py
```

Open [http://localhost:8501](http://localhost:8501) and watch articles appear.

---

## Stack

| Component | Tool | Cost |
|---|---|---|
| Agent orchestration | LangGraph | Free |
| Web search | Tavily | Free (1K/month) |
| Relevance scoring | Groq / LLaMA 3.3 70B | Free | OR Claude Haiku
| Summarisation | Claude claude-sonnet-4-6 | ~$0.002 per article |
| Storage | SQLite | Free |
| UI | Streamlit | Free |

**Cost for a full demo run (10 iterations, ~5 articles saved):** under $0.02.

---

## Setup (under 5 minutes)

```bash
# 1. Enter the project
cd ai-research-agent

# 2. Create virtual environment
python -m venv venv && source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env — add your 3 API keys
```

**Get your free API keys:**
- **Groq:** https://console.groq.com — free, no credit card
- **Anthropic:** https://console.anthropic.com 
- **Tavily:** https://tavily.com — free tier, 1,000 searches/month

```bash
# 5. Start the research loop
python main.py "your topic here"

# 6. In a second terminal, open the live feed UI
streamlit run ui/app.py
```

---

## Run Tests

No API keys needed — all LLM and search calls are mocked.

```bash
pytest tests/ -v
```

---

## Loop Engineering vs Normal Prompting

| You prompting an AI | Loop Engineering |
|---|---|
| You open ChatGPT | You start `python main.py` |
| You type "find me articles on X" | The loop types it for you, on a schedule |
| You read the results | The agent scores and filters them |
| You save the good ones | The agent saves them automatically |
| You come back tomorrow and do it again | The loop already ran 48 times while you slept |
| **You are in the loop** | **You are outside the loop** |

---

## Project Structure

```
ai-research-agent/
├── main.py              # the engineered loop — the whole point of this project
├── agent/
│   ├── graph.py         # LangGraph: search → score → dedup → summarise → save
│   ├── tools.py         # Tavily search + SQLite operations
│   ├── prompts.py       # all LLM prompts as constants
│   └── models.py        # Pydantic models + AgentState
├── ui/
│   └── app.py           # Streamlit live feed (auto-refreshes every 10s)
├── tests/
│   ├── test_tools.py    # 13 unit tests — in-memory SQLite
│   └── test_graph.py    # 11 integration tests — mocked LLMs
├── requirements.txt
└── .env.example
```

---

*Built for Agentic Data Lab (@agenticdatalab) — real AI engineering builds, no fluff.*
