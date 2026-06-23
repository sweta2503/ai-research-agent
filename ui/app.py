"""
Streamlit live feed — articles + live cost dashboard.
Auto-refreshes every 10 seconds.

Run: streamlit run ui/app.py
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent.tools import (
    get_all_articles,
    get_all_tasks,
    get_article_count,
    get_cost_summary,
    init_database,
)

st.set_page_config(page_title="AI Research Agent", page_icon="🔍", layout="wide")
init_database()

# ── Header ────────────────────────────────────────────────────────────────────

st.title("🔍 AI Research Agent")
st.caption("Loop Engineering in action — your AI finds and summarises articles while you do nothing.")

# ── Tabs ─────────────────────────────────────────────────────────────────────

tab_feed, tab_cost, tab_plan = st.tabs(["📰 Article Feed", "💰 Live Cost Tracker", "📋 Plan Progress"])

# ── Controls (shared) ─────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Filters")
    topic_filter = st.text_input("Topic", placeholder="e.g. AI agents LangGraph 2026")
    min_score = st.slider("Min relevance score", 0.0, 10.0, 6.0, 0.5)
    st.divider()
    st.caption("Auto-refreshes every 10 seconds")
    st.caption("Start the loop:  \n`python main.py 'your topic'`  \nor  \n`python main.py --plan`")


def render_feed():
    articles = get_all_articles(topic=topic_filter if topic_filter else None, limit=50)
    articles = [a for a in articles if a["relevance_score"] >= min_score]
    total = get_article_count(topic_filter if topic_filter else None)

    c1, c2, c3 = st.columns(3)
    high = sum(1 for a in articles if a["relevance_score"] >= 8)
    medium = sum(1 for a in articles if 6 <= a["relevance_score"] < 8)
    c1.metric("Total discovered", total)
    c2.metric("High relevance (8+)", high)
    c3.metric("Medium (6–7)", medium)

    if not articles:
        st.info("No articles yet.\n\nStart: `python main.py 'your topic here'`")
        return

    for article in articles:
        score = article["relevance_score"]
        badge = "🟢" if score >= 8 else ("🟡" if score >= 6 else "🔴")
        label = "High" if score >= 8 else ("Medium" if score >= 6 else "Low")

        with st.expander(
            f"{badge} **{article['title']}** · {article['source']} · {score:.1f}/10 ({label})"
        ):
            col_a, col_b = st.columns([2, 1])
            with col_a:
                st.markdown("**Summary**")
                st.write(article["summary"])
                st.info(f"💡 **Key insight:** {article['key_insight']}")
            with col_b:
                st.markdown(f"**Topic:** `{article['topic']}`")
                st.markdown(f"**Saved:** {article['saved_at'][:19]}")
                st.markdown(f"[Read article →]({article['url']})")


def render_cost():
    summary = get_cost_summary(topic_filter if topic_filter else None)

    if summary["iterations"] == 0:
        st.info("No cost data yet. Start the loop first.")
        return

    # ── Top metrics ───────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total cost", f"${summary['total_cost_usd']:.4f}")
    c2.metric("Total tokens", f"{summary['total_input_tokens'] + summary['total_output_tokens']:,}")
    c3.metric("Iterations run", summary["iterations"])
    saved = summary["total_articles_saved"]
    cpp = summary["total_cost_usd"] / saved if saved > 0 else 0
    c4.metric("Cost per article", f"${cpp:.4f}")

    st.divider()

    # ── Token breakdown ───────────────────────────────────────────────────────
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Token breakdown")
        st.markdown(f"- Input tokens: **{summary['total_input_tokens']:,}**")
        st.markdown(f"- Output tokens: **{summary['total_output_tokens']:,}**")
        st.markdown(f"- Total: **{summary['total_input_tokens'] + summary['total_output_tokens']:,}**")

    with col_right:
        st.markdown("#### Pricing used")
        st.markdown("| Model | Input | Output |")
        st.markdown("|---|---|---|")
        st.markdown("| Claude Haiku | $0.80 / 1M | $4.00 / 1M |")
        st.markdown("| Claude Sonnet | $3.00 / 1M | $15.00 / 1M |")

    st.divider()

    # ── Downside warning ─────────────────────────────────────────────────────
    st.markdown("#### ⚠️ Cost projection — the honest take")
    iterations_per_hour = 3600 / int(os.getenv("LOOP_INTERVAL_SECONDS", "30"))
    avg_cost = summary["total_cost_usd"] / summary["iterations"] if summary["iterations"] else 0
    hourly = avg_cost * iterations_per_hour
    daily = hourly * 24
    monthly = daily * 30

    w1, w2, w3 = st.columns(3)
    w1.metric("Per hour (projected)", f"${hourly:.3f}")
    w2.metric("Per day (projected)", f"${daily:.2f}")
    w3.metric("Per month (projected)", f"${monthly:.2f}")

    if monthly > 5:
        st.warning(
            f"⚠️ At this search interval and topic, running 24/7 costs ~**${monthly:.2f}/month**. "
            "Consider increasing `LOOP_INTERVAL_SECONDS` or switching to a goal loop that stops when enough articles are found."
        )
    else:
        st.success(f"✅ Projected cost is low (~${monthly:.2f}/month at current rate). Good to run continuously.")

    st.divider()

    # ── Per-iteration table ───────────────────────────────────────────────────
    st.markdown("#### Per-iteration log")
    rows = summary.get("rows", [])
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)[["iteration", "topic", "input_tokens", "output_tokens", "cost_usd", "articles_saved", "logged_at"]]
        df["cost_usd"] = df["cost_usd"].map("${:.4f}".format)
        df["logged_at"] = df["logged_at"].str[:19]
        st.dataframe(df, use_container_width=True)


def render_plan():
    st.markdown("#### plan.md progress")
    plan_path = "plan.md"
    if not Path(plan_path).exists():
        st.info("No plan.md found. Run `python main.py --plan` to create one and start.")
        return

    pending, completed = get_all_tasks(plan_path)
    total = len(pending) + len(completed)

    if total == 0:
        st.info("plan.md has no tasks. Add tasks under `## Tasks` as `- [ ] your task`.")
        return

    progress = len(completed) / total if total else 0
    st.progress(progress, text=f"{len(completed)} / {total} tasks complete")

    if completed:
        st.markdown("##### ✅ Completed")
        for t in completed:
            st.markdown(f"- ~~{t}~~")

    if pending:
        st.markdown("##### ⏳ Pending")
        for t in pending:
            st.markdown(f"- {t}")

    if not pending:
        st.success("All tasks in plan.md are complete!")
        st.markdown("Reset by editing plan.md — change `- [x]` back to `- [ ]`")


# ── Main render loop ──────────────────────────────────────────────────────────

while True:
    with tab_feed:
        render_feed()
    with tab_cost:
        render_cost()
    with tab_plan:
        render_plan()

    time.sleep(10)
    st.rerun()
