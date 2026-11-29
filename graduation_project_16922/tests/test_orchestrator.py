"""Pytest suite: one test per acceptance criterion / functional requirement."""
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.agents import assessor_agent, orchestrator  # noqa: E402
from src.agents.assessor_agent import build_assessor_graph  # noqa: E402
from src.schemas import AssessorVerdict, verdict_parser  # noqa: E402
from src.tools import code_repl, db_queries, rag_retriever  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def stores():
    """Build the SQLite DB and the ChromaDB collection once for the whole run."""
    db_queries.build_database()
    return rag_retriever.ingest()


# ---- Sprint 1: ingestion -----------------------------------------------------
def test_chunks_are_500_tokens_with_50_overlap():
    text = " ".join(f"word{i}" for i in range(1200))
    chunks = rag_retriever.split_text(text)
    assert all(rag_retriever.count_tokens(c) <= 500 for c in chunks)
    assert rag_retriever.count_tokens(chunks[0]) == 500
    tail = chunks[0].split()[-50:]
    assert chunks[1].split()[:50] == tail          # exactly 50 shared tokens


def test_ingestion_stores_all_chunks(stores):
    assert stores["documents"] >= 7 and stores["stored"] == stores["chunks"] >= 8


def test_retrieval_within_one_second():
    res = rag_retriever.retrieve("how does MemorySaver keep memory per thread id")
    assert res["chunks"] and res["error"] is None
    assert res["ms"] < config.RETRIEVAL_BUDGET_MS and res["within_budget"]


# ---- Sprint 1: Pydantic parser -----------------------------------------------
def test_verdict_schema_accepts_valid_and_rejects_invalid():
    ok = verdict_parser.parse('{"score": 80, "feedback_points": ["[correctness] +60/60: ok"], "pass_status": "pass"}')
    assert isinstance(ok, AssessorVerdict)
    for bad in ('{"score": 180, "feedback_points": ["x"], "pass_status": "pass"}',
                '{"score": 50, "feedback_points": [], "pass_status": "fail"}',
                '{"score": 50, "feedback_points": ["x"], "pass_status": "maybe"}'):
        with pytest.raises(Exception):
            verdict_parser.parse(bad)


# ---- Sprint 1: tools ---------------------------------------------------------
def test_sql_tool_returns_learner_record():
    rec = db_queries.parse_record(db_queries.lookup_learner.invoke({"learner_id": "SPR-1001"}))
    assert rec["completed_modules"] == 12 and rec["target_salary_egp"] == 30000 and "Fawry" in rec["preferred_employers"]


def test_sql_tool_is_injection_safe_and_falls_back():
    out = db_queries.lookup_learner.invoke({"learner_id": "x' OR '1'='1"})
    assert out.startswith(config.UNABLE_TO_VERIFY)


def test_sql_tool_fallback_when_database_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(db_queries, "SQLITE_PATH", tmp_path / "nope.sqlite")
    assert db_queries.lookup_learner.invoke({"learner_id": "SPR-1001"}).startswith(config.UNABLE_TO_VERIFY)


def test_repl_captures_stdout_and_runtime_error():
    assert code_repl.run_python("print(6*7)")["stdout"] == "42"
    assert "ZeroDivisionError" in code_repl.run_python("print(1/0)")["error"]


@pytest.mark.parametrize("code", ["import os", "import subprocess", "open('x')", "eval('1')"])
def test_repl_refuses_dangerous_code(code):
    with pytest.raises(code_repl.ReplUnavailable):
        code_repl.run_python(code)


def test_repl_timeout():
    with pytest.raises(code_repl.ReplUnavailable):
        code_repl.run_python("while True: pass")


# ---- Sprint 2: routing, memory, RAG, evaluator loop, HITL -------------------------------
def test_router_sends_questions_and_code_to_different_agents():
    app = orchestrator.build_orchestrator()
    adv = orchestrator.ask(app, "SPR-1002", "How many modules are left for me?")
    ass = orchestrator.ask(app, "SPR-1003", "grade my code", "print(110)", "ex_even_sum")
    assert adv["intent"] == "advise" and ass["intent"] == "assess"


def test_memory_is_isolated_per_student_thread():
    app = orchestrator.build_orchestrator()
    orchestrator.ask(app, "SPR-1002", "How do I stop the bot forgetting me between sessions?")
    second = orchestrator.ask(app, "SPR-1002", "what about my second employer?")
    other = orchestrator.ask(app, "SPR-1003", "How many modules have I completed?")
    assert "earlier question" in second["final_answer"] and "e& Egypt" in second["final_answer"]
    assert "earlier question" not in other["final_answer"]
    assert len(second["messages"]) > len(other["messages"])


def test_agentic_rag_reformulates_when_context_is_weak():
    app = orchestrator.build_orchestrator()
    res = orchestrator.ask(app, "SPR-1002", "How do I stop the bot forgetting me between sessions?")
    assert res["rag_attempts"] == 2 and res["context_ok"]
    assert any("reformulated" in t for t in res["trace"])


def test_unrelated_question_gets_unable_to_verify():
    app = orchestrator.build_orchestrator()
    res = orchestrator.ask(app, "SPR-1002", "which spices go in koshari")
    assert res["final_answer"].startswith(config.UNABLE_TO_VERIFY)


def test_evaluator_optimizer_improves_and_stops_at_three():
    g = build_assessor_graph()
    code = 'def f():\n    """doc"""\n    return 110\n\nprint(f())\n'
    res = g.invoke({"code_submission": code, "exercise_id": "ex_even_sum"})
    assert res["refinements"] <= config.MAX_REFINEMENTS and res["judge"]["approved"]
    assert len(res["verdict"]["feedback_points"]) == 4


def test_refinement_loop_is_capped_when_judge_never_approves(monkeypatch):
    from src.llm import OfflineChatModel
    monkeypatch.setattr(OfflineChatModel, "_judge",
                        lambda self, text: AIMessage(content='{"approved": false, "issues": ["still not good enough"]}'))
    res = build_assessor_graph().invoke({"code_submission": "print(110)", "exercise_id": "ex_even_sum"})
    assert res["refinements"] == config.MAX_REFINEMENTS == 3
    assert "halted after 3 refinements" in res["final_answer"]


def test_repl_failure_yields_structured_unable_to_verify():
    res = build_assessor_graph().invoke({"code_submission": "import os", "exercise_id": "ex_even_sum"})
    assert res["final_answer"].startswith(config.UNABLE_TO_VERIFY) and not res["graded_ok"]


def test_tier1_placement_pauses_then_resumes_on_approval():
    app = orchestrator.build_orchestrator()
    first = orchestrator.ask(app, "SPR-1001", "Recommend me for a placement at Fawry")
    payload = first["__interrupt__"][0].value
    assert payload["type"] == "placement_approval" and payload["request"]["employer"] == "Fawry"
    done = orchestrator.resume(app, "SPR-1001", "approve")
    assert done["placement"]["released"] is True and "APPROVED" in done["final_answer"]


def test_tier1_rejection_blocks_release():
    app = orchestrator.build_orchestrator()
    orchestrator.ask(app, "SPR-1001", "Recommend me for a placement at Fawry")
    done = orchestrator.resume(app, "SPR-1001", "reject")
    assert done["placement"]["released"] is False and "REJECTED" in done["final_answer"]


def test_non_tier1_placement_is_released_without_pause():
    app = orchestrator.build_orchestrator()
    res = orchestrator.ask(app, "SPR-1003", "Can you recommend me for a job placement?")
    assert "__interrupt__" not in res and res["placement"]["released"] is True


def test_every_function_has_a_docstring():
    import inspect
    import importlib
    for mod in ["src.config", "src.state", "src.llm", "src.schemas", "src.tools.rag_retriever", "src.tools.db_queries",
                "src.tools.code_repl", "src.agents.advisor_agent", "src.agents.assessor_agent", "src.agents.orchestrator", "src.main"]:
        m = importlib.import_module(mod)
        assert inspect.getdoc(m), mod
        for name, fn in inspect.getmembers(m, inspect.isfunction):
            if fn.__module__ == mod:
                assert inspect.getdoc(fn), f"{mod}.{name} has no docstring"
