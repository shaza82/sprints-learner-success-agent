"""Command-line entry point: ingest, then run the demo scenarios end to end.

    python -m src.main                # all scenarios, human decision auto-approved
    python -m src.main --interactive  # asks you (the human reviewer) at the HITL pause
    python -m src.main --scenario hitl

Scenarios: advise (Agentic RAG + SQL), memory (multi-turn thread), assess (sandbox +
evaluator-optimizer), hitl (tier-1 interrupt), fallback (database / REPL failure).
Results are written to ``outputs/run_output.json``; the verbose message log goes to
``outputs/run_log.txt``.
"""
import argparse
import json

from .agents.orchestrator import ask, build_orchestrator, resume
from .config import RUN_LOG, ROOT, SQLITE_PATH
from .logging_utils import log_line
from .tools import db_queries, rag_retriever

GOOD_CODE = '''def even_sum(limit):
    """Return the sum of even numbers from 1 to limit (Sprint 1 exercise)."""
    try:
        return sum(i for i in range(1, limit + 1) if i % 2 == 0)
    except TypeError:
        return 0


print(even_sum(20))
'''
BUGGY_CODE = "total = 0\nfor n in range(1, 21):\n    if n % 2 == 0:\n        total += n\nprint(totl)\n"
UNSAFE_CODE = "import os\nprint(os.listdir('.'))\n"


def banner(title: str) -> None:
    """Print a visible scenario header (also written to the run log)."""
    log_line("\n" + "=" * 78 + f"\nSCENARIO: {title}\n" + "=" * 78)


def run(scenarios, interactive: bool) -> dict:
    """Execute the chosen scenarios and return a JSON-serialisable summary."""
    out = {}
    app = build_orchestrator()
    if "advise" in scenarios:
        banner("advise - Agentic RAG with self-reflection + ReAct SQL tool (student SPR-1002)")
        r = ask(app, "SPR-1002", "How do I stop the bot forgetting me between sessions?")
        out["advise"] = {"answer": r["final_answer"], "trace": r["trace"], "retrieval_ms": r["retrieval_ms"],
                         "rag_attempts": r["rag_attempts"]}
    if "memory" in scenarios:
        banner("memory - same student, second turn on the same thread (MemorySaver)")
        r = ask(app, "SPR-1002", "what about my second employer?")
        out["memory"] = {"answer": r["final_answer"], "messages_in_thread": len(r["messages"])}
    if "assess" in scenarios:
        banner("assess - sandboxed grading + evaluator-optimizer loop (student SPR-1003)")
        r = ask(app, "SPR-1003", "Please grade my code for the even-sum exercise", GOOD_CODE, "ex_even_sum")
        out["assess_good"] = {"answer": r["final_answer"], "refinements": r["refinements"], "trace": r["trace"]}
        r = ask(app, "SPR-1003", "Please grade my code for the even-sum exercise", BUGGY_CODE, "ex_even_sum")
        out["assess_buggy"] = {"answer": r["final_answer"], "refinements": r["refinements"]}
    if "hitl" in scenarios:
        banner("hitl - placement recommendation for tier-1 partner Fawry pauses for a human (student SPR-1001)")
        r = ask(app, "SPR-1001", "Can you recommend me for a job placement at Fawry? What should I know?")
        pause = r["__interrupt__"][0].value
        log_line(f"  [HITL] graph paused. Payload for the reviewer: {json.dumps(pause)}")
        decision = input("Reviewer decision (approve/reject): ") if interactive else "approve - verified by placement lead"
        r = resume(app, "SPR-1001", decision)
        out["hitl"] = {"interrupt": pause, "decision": decision, "answer": r["final_answer"], "placement": r["placement"]}
    if "fallback" in scenarios:
        banner("fallback - tools fail, the agent answers 'Unable to verify'")
        r = ask(app, "SPR-1004", "Please grade my code", UNSAFE_CODE, "ex_even_sum")
        out["fallback_repl"] = {"answer": r["final_answer"]}
        good = db_queries.SQLITE_PATH
        db_queries.SQLITE_PATH = ROOT / "outputs" / "missing.sqlite"
        try:
            r = ask(app, "SPR-1004", "What does the readiness status mean, and how many modules have I completed?")
        finally:
            db_queries.SQLITE_PATH = good
        out["fallback_db"] = {"answer": r["final_answer"]}
    return out


def main() -> None:
    """Parse arguments, (re)build the data stores and run the scenarios."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="all", choices=["all", "advise", "memory", "assess", "hitl", "fallback"])
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()
    if RUN_LOG.exists():
        RUN_LOG.unlink()
    n = db_queries.build_database()
    stats = rag_retriever.ingest()
    log_line(f"[setup] SQLite learners loaded: {n} | ChromaDB: {stats}")
    order = ["advise", "memory", "assess", "hitl", "fallback"]
    chosen = order if args.scenario == "all" else [args.scenario]
    result = run(chosen, args.interactive)
    (ROOT / "outputs" / "run_output.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log_line("\n[done] results saved to outputs/run_output.json")


if __name__ == "__main__":
    main()
