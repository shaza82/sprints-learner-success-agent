"""Assessor Agent: sandboxed grading with an Evaluator-Optimizer loop (Sprint 1 + 2).

Flow: ``run_code`` (Python REPL tool) -> ``grade`` (prompt | model | Pydantic parser)
-> ``judge`` (LLM as a judge against the rubric) -> approved? finish : ``refine`` and
grade again. The loop halts after ``MAX_REFINEMENTS`` (3) no matter what, and any
failure of the sandbox yields the structured "Unable to verify" answer.
"""
import json
from typing import Dict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from ..config import MAX_REFINEMENTS, UNABLE_TO_VERIFY
from ..llm import get_llm
from ..logging_utils import log_line, log_message
from ..schemas import (GRADER_PROMPT, JUDGE_PROMPT, AssessorVerdict, JudgeReview, judge_parser, load_exercises,
                       load_rubric, verdict_parser)
from ..state import OrchestratorState
from ..tools import code_repl


def run_code_node(state: OrchestratorState) -> Dict:
    """Execute the learner's snippet in the sandbox and keep stdout/error as evidence.

    Maps to the Sprint 1 Python REPL tool. If the sandbox itself fails (refused code,
    timeout) the graph is marked ungradable and later routes to the fallback.
    """
    ex = load_exercises().get(state.get("exercise_id", ""), {})
    code = state.get("code_submission", "")
    call = AIMessage(content="", tool_calls=[{"name": "python_repl", "args": {"code": code[:60]}, "id": "repl-1"}])
    log_message("assessor->tools", call)
    try:
        result = code_repl.run_python(code)
        result.update(code=code, expected_stdout=ex.get("expected_stdout", ""), prompt=ex.get("prompt", ""))
        msg = ToolMessage(content=json.dumps({k: result[k] for k in ("stdout", "error", "returncode")}), tool_call_id="repl-1")
        log_message("tools->assessor", msg)
        return {"repl_result": result, "graded_ok": True, "refinements": 0, "messages": [call, msg],
                "trace": ["assessor: sandbox run finished"]}
    except code_repl.ReplUnavailable as exc:
        msg = ToolMessage(content=f"{UNABLE_TO_VERIFY}: {exc}", tool_call_id="repl-1")
        log_message("tools->assessor", msg)
        return {"repl_result": {}, "graded_ok": False, "refinements": 0, "messages": [call, msg],
                "verdict": {"score": 0, "feedback_points": [f"{UNABLE_TO_VERIFY}: {exc}"], "pass_status": "fail"},
                "trace": [f"assessor: sandbox failure -> {exc}"]}


def grade_node(state: OrchestratorState) -> Dict:
    """Ask the grader chain for a structured ``AssessorVerdict``.

    The first pass only scores correctness; after each judge critique the grader widens
    its focus. Output is validated by ``PydanticOutputParser`` (bad JSON raises).
    """
    prev = state.get("verdict") or {}
    focus = [p.split("]")[0][1:] for p in prev.get("feedback_points", [])] or ["correctness"]
    critique = " ".join((state.get("judge") or {}).get("issues", []))
    chain = GRADER_PROMPT | get_llm("grader") | verdict_parser
    verdict: AssessorVerdict = chain.invoke({
        "format_instructions": verdict_parser.get_format_instructions().replace("{", "{{").replace("}", "}}"),
        "rubric": json.dumps(load_rubric()), "evidence": json.dumps(state["repl_result"]),
        "focus": json.dumps(focus), "critique": critique})
    ai = AIMessage(content=verdict.model_dump_json())
    log_message("grader", ai)
    return {"verdict": verdict.model_dump(), "messages": [ai],
            "trace": [f"assessor: grade round {state.get('refinements', 0)} -> {verdict.score} ({verdict.pass_status}), "
                      f"{len(verdict.feedback_points)} criteria"]}


def judge_node(state: OrchestratorState) -> Dict:
    """LLM-as-a-judge: review the verdict against the explicit rubric before release."""
    chain = JUDGE_PROMPT | get_llm("judge") | judge_parser
    review: JudgeReview = chain.invoke({
        "format_instructions": judge_parser.get_format_instructions().replace("{", "{{").replace("}", "}}"),
        "rubric": json.dumps(load_rubric()), "verdict": json.dumps(state["verdict"])})
    ai = AIMessage(content=review.model_dump_json())
    log_message("judge", ai)
    return {"judge": review.model_dump(), "messages": [ai],
            "trace": [f"assessor: judge approved={review.approved} issues={len(review.issues)}"]}


def after_judge(state: OrchestratorState) -> str:
    """Conditional edge: finish when approved or at the 3-refinement cap, else refine."""
    if state["judge"]["approved"]:
        return "finish"
    if state.get("refinements", 0) >= MAX_REFINEMENTS:
        return "finish"
    return "refine"


def refine_node(state: OrchestratorState) -> Dict:
    """Count one refinement iteration and hand the judge's critique back to the grader."""
    n = state.get("refinements", 0) + 1
    log_line(f"  [loop] refinement {n}/{MAX_REFINEMENTS}: {state['judge']['issues']}")
    return {"refinements": n, "trace": [f"assessor: refinement {n}/{MAX_REFINEMENTS}"]}


def finish_node(state: OrchestratorState) -> Dict:
    """Compose the learner-facing grading message (or the structured fallback)."""
    v = state["verdict"]
    if not state.get("graded_ok", True):
        reason = v["feedback_points"][0].split(": ", 1)[-1]
        text = f"{UNABLE_TO_VERIFY}: the code runner could not execute the submission ({reason}). Please ask a human coach to review it."
    else:
        approved = state["judge"]["approved"]
        note = "" if approved else (f" (halted after {MAX_REFINEMENTS} refinements without full judge approval; "
                                    "flagged for a human coach)")
        text = (f"Grade: {v['score']}/100 - {v['pass_status'].upper()}{note}\n" +
                "\n".join(f"- {p}" for p in v["feedback_points"]))
    return {"final_answer": text, "messages": [AIMessage(content=text)], "trace": ["assessor: finished"]}


def route_after_run(state: OrchestratorState) -> str:
    """Skip grading entirely when the sandbox itself failed."""
    return "grade" if state.get("graded_ok") else "finish"


def build_assessor_graph():
    """Compile the Assessor sub-graph (usable stand-alone or as an orchestrator node)."""
    g = StateGraph(OrchestratorState)
    g.add_node("run_code", run_code_node)
    g.add_node("grade", grade_node)
    g.add_node("judge", judge_node)
    g.add_node("refine", refine_node)
    g.add_node("finish", finish_node)
    g.add_edge(START, "run_code")
    g.add_conditional_edges("run_code", route_after_run, {"grade": "grade", "finish": "finish"})
    g.add_edge("grade", "judge")
    g.add_conditional_edges("judge", after_judge, {"refine": "refine", "finish": "finish"})
    g.add_edge("refine", "grade")
    g.add_edge("finish", END)
    return g.compile()
