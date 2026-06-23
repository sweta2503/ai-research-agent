"""
Loop Engineering — AI Research Agent
=====================================

Two modes:

  LOOP MODE (default)  — heartbeat loop on a single topic
    python main.py "AI agents LangGraph 2026"

  PLAN MODE            — works through plan.md one task at a time, then reports
    python main.py --plan
    python main.py --plan plan.md          # custom plan file
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

from agent.graph import create_agent_graph
from agent.models import AgentState
from agent.tools import (
    get_all_articles,
    get_all_tasks,
    get_article_count,
    get_cost_summary,
    init_database,
    log_iteration_cost,
    mark_task_complete,
    get_pending_tasks,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

LOOP_INTERVAL = int(os.getenv("LOOP_INTERVAL_SECONDS", "30"))
MAX_ITERATIONS = int(os.getenv("MAX_LOOP_ITERATIONS", "100"))


# ── shared helpers ────────────────────────────────────────────────────────────

def _initial_state(topic: str, iteration: int) -> AgentState:
    return {
        "topic": topic,
        "iteration": iteration,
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


def _run_iteration(graph, topic: str, iteration: int) -> dict:
    result = graph.invoke(_initial_state(topic, iteration))
    log_iteration_cost(
        iteration=iteration,
        topic=topic,
        input_tokens=result.get("iteration_input_tokens", 0),
        output_tokens=result.get("iteration_output_tokens", 0),
        cost_usd=result.get("iteration_cost_usd", 0.0),
        articles_saved=result.get("articles_saved", 0),
        logged_at=datetime.now().isoformat(),
    )
    return result


def _print_cost_report(topic: Optional[str] = None) -> None:
    summary = get_cost_summary(topic)
    logger.info("━" * 60)
    logger.info("  COST REPORT")
    logger.info("  Iterations run    : %d", summary["iterations"])
    logger.info("  Total input tokens: %d", summary["total_input_tokens"])
    logger.info("  Total output tokens: %d", summary["total_output_tokens"])
    logger.info("  Total tokens      : %d",
                summary["total_input_tokens"] + summary["total_output_tokens"])
    logger.info("  Total cost        : $%.4f USD", summary["total_cost_usd"])
    logger.info("  Articles saved    : %d", summary["total_articles_saved"])
    if summary["total_articles_saved"] > 0:
        cost_per = summary["total_cost_usd"] / summary["total_articles_saved"]
        logger.info("  Cost per article  : $%.4f USD", cost_per)
    logger.info("━" * 60)


# ── LOOP MODE ─────────────────────────────────────────────────────────────────

def run_loop(topic: str) -> None:
    """Heartbeat loop — runs indefinitely on a single topic."""
    init_database()
    graph = create_agent_graph()
    iteration = 0
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("  LOOP MODE — AI RESEARCH AGENT")
    logger.info("  Topic    : %s", topic)
    logger.info("  Interval : %ds | Max: %d iterations", LOOP_INTERVAL, MAX_ITERATIONS)
    logger.info("  UI       : streamlit run ui/app.py")
    logger.info("=" * 60)

    try:
        while iteration < MAX_ITERATIONS:
            iteration += 1
            elapsed = time.time() - start_time
            logger.info("━━━  Loop %d / %d  |  Running %s  ━━━",
                        iteration, MAX_ITERATIONS, _fmt_elapsed(elapsed))

            result = _run_iteration(graph, topic, iteration)

            logger.info(
                "  Found: %d  |  New: %d  |  DB total: %d  |  Tokens: %d  |  Cost: $%.4f",
                result.get("articles_found", 0),
                result.get("articles_saved", 0),
                get_article_count(topic),
                result.get("iteration_input_tokens", 0) + result.get("iteration_output_tokens", 0),
                result.get("iteration_cost_usd", 0.0),
            )

            if iteration < MAX_ITERATIONS:
                logger.info("  Sleeping %ds…\n", LOOP_INTERVAL)
                time.sleep(LOOP_INTERVAL)

    except KeyboardInterrupt:
        logger.info("\nStopped by user.")
    finally:
        total_elapsed = time.time() - start_time
        logger.info("  Total runtime: %s", _fmt_elapsed(total_elapsed))
        _print_cost_report(topic)


# ── PLAN MODE ─────────────────────────────────────────────────────────────────

def run_plan(plan_path: str = "plan.md") -> None:
    """
    Works through plan.md one task at a time.
    Marks each task complete as it finishes.
    Prints a full report at the end.
    """
    init_database()
    graph = create_agent_graph()
    start_time = time.time()

    pending, completed_before = get_all_tasks(plan_path)
    total_tasks = len(pending) + len(completed_before)

    logger.info("=" * 60)
    logger.info("  PLAN MODE — AI RESEARCH AGENT")
    logger.info("  Plan     : %s", plan_path)
    logger.info("  Tasks    : %d pending / %d already done / %d total",
                len(pending), len(completed_before), total_tasks)
    logger.info("  UI       : streamlit run ui/app.py")
    logger.info("=" * 60)

    if not pending:
        logger.info("No pending tasks in %s. Add tasks and re-run.", plan_path)
        return

    results_by_task: dict = {}

    for i, task in enumerate(pending, start=1):
        logger.info("\n📋  Task %d / %d: %s", i, len(pending), task)
        result = _run_iteration(graph, task, i)

        mark_task_complete(task, plan_path)
        results_by_task[task] = {
            "articles_found": result.get("articles_found", 0),
            "articles_saved": result.get("articles_saved", 0),
            "tokens": result.get("iteration_input_tokens", 0) + result.get("iteration_output_tokens", 0),
            "cost_usd": result.get("iteration_cost_usd", 0.0),
            "summaries": result.get("summaries", []),
        }

        logger.info(
            "  ✅ Done — Found: %d | Saved: %d | Tokens: %d | Cost: $%.4f",
            result.get("articles_found", 0),
            result.get("articles_saved", 0),
            result.get("iteration_input_tokens", 0) + result.get("iteration_output_tokens", 0),
            result.get("iteration_cost_usd", 0.0),
        )

        # brief pause between tasks so we don't hammer rate limits
        if i < len(pending):
            time.sleep(3)

    # ── Final Report ──────────────────────────────────────────────────────────
    total_elapsed = time.time() - start_time
    logger.info("\n" + "=" * 60)
    logger.info("  PLAN COMPLETE — FINAL REPORT")
    logger.info("  Runtime: %s", _fmt_elapsed(total_elapsed))
    logger.info("=" * 60)

    for task, r in results_by_task.items():
        logger.info("\n  📌 %s", task)
        logger.info("     Articles saved: %d | Cost: $%.4f", r["articles_saved"], r["cost_usd"])
        for s in r["summaries"][:2]:
            logger.info("     • %s", s.key_insight)

    logger.info("")
    _print_cost_report()

    logger.info("\n  All articles → Streamlit: streamlit run ui/app.py")
    logger.info("  All tasks marked complete in %s", plan_path)


# ── helpers ───────────────────────────────────────────────────────────────────

def _fmt_elapsed(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s" if m else f"{s}s"


from typing import Optional


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Research Agent — Loop Engineering")
    parser.add_argument("topic", nargs="?", default="AI agents LangGraph 2026",
                        help="Topic to research (loop mode)")
    parser.add_argument("--plan", nargs="?", const="plan.md", metavar="FILE",
                        help="Run in plan mode using plan.md (or a custom file)")
    args = parser.parse_args()

    if args.plan is not None:
        run_plan(args.plan)
    else:
        run_loop(args.topic)
