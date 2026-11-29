"""Orchestrator: the unified StateGraph that routes, remembers and escalates (Sprint 2).

Graph:  START -> router -> {advisor | assessor} -> placement_review -> finalize -> END

* ``router`` labels the intent (advise / assess) and resets the per-turn fields.
* ``advisor`` and ``assessor`` are compiled sub-graphs (the worker agents).
* ``placement_review`` is the Human-in-the-Loop gate: for a tier-1 partner (Fawry) it
  calls LangGraph's ``interrupt`` and pauses until a human approves or rejects.
* A ``MemorySaver`` checkpointer keeps one conversation per student (thread id), which
  is also what lets a paused run be resumed later.
"""
from typing import Dict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..config import TIER1_PARTNERS
from ..llm import get_llm
from ..logging_utils import log_line, log_message
from ..state import OrchestratorState
from .advisor_agent import build_advisor_graph
from .assessor_agent import build_assessor_graph

PLACEMENT_WORDS = ("placement", "job", "hire", "apply", "interview", "fawry", "recommend me")


def router_node(state: OrchestratorState) -> Dict:
    """Classify the learner's message as ``advise`` or ``assess`` and reset turn fields.

    Per-turn fields are cleared because the checkpointer keeps the previous turn's
    state; the message history and student id are deliberately kept (memory).
    """
    last = state["messages"][-1]
    log_message("learner->orchestrator", last)
    text = str(last.content) + ("\n```\n" + state["code_submission"] if state.get("code_submission") else "")
    intent = str(get_llm("router").invoke(text).content).strip()
    log_line(f"  [router] intent={intent}")
    return {"intent": intent, "query": "", "context": [], "context_sources": [], "context_ok": False, "rag_attempts": 0,
            "rag_stop": False, "profile": {}, "verdict": {}, "judge": {}, "refinements": 0, "placement": {},
            "human_decision": "", "final_answer": "", "trace": [f"router: intent={intent}"]}


def route_by_intent(state: OrchestratorState) -> str:
    """Conditional edge used by the router: advisor for questions, assessor for code."""
    return "assessor" if state["intent"] == "assess" else "advisor"


def placement_review_node(state: OrchestratorState) -> Dict:
    """Build a placement recommendation and pause for human approval if the partner is tier-1.

    Uses ``interrupt`` (Sprint 2: Human-in-the-Loop). Nothing is released to the learner
    before the reviewer's decision arrives through ``Command(resume=...)``.
    """
    profile = state.get("profile") or {}
    question = next(str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
    asked = any(w in question.lower() for w in PLACEMENT_WORDS)
    if state.get("intent") != "advise" or not profile or not asked:
        return {"trace": ["placement: no recommendation requested"]}
    if profile.get("readiness") != "Ready for Placement":
        note = f"Placement recommendation withheld: status is '{profile.get('readiness')}', not 'Ready for Placement'."
        return {"placement": {"released": False, "reason": "not ready"}, "final_answer": state["final_answer"] + "\n" + note,
                "trace": ["placement: learner not ready, nothing to approve"]}
    employers = [e.strip() for e in str(profile["preferred_employers"]).split(",")]
    tier1 = [e for e in employers if e.lower() in TIER1_PARTNERS]
    target = tier1[0] if tier1 else employers[0]
    rec = {"learner_id": profile["learner_id"], "name": profile["name"], "employer": target, "tier1": bool(tier1),
           "score": profile["python_score"], "modules": profile["completed_modules"]}
    if not tier1:
        text = f"Placement recommendation for {target} released automatically (not a tier-1 partner)."
        return {"placement": {**rec, "released": True}, "final_answer": state["final_answer"] + "\n" + text,
                "trace": [f"placement: auto-released to {target}"]}
    log_line(f"  [HITL] tier-1 partner '{target}' -> pausing for human approval")
    decision = interrupt({"type": "placement_approval", "request": rec,
                          "question": f"Approve sending {rec['name']} ({rec['learner_id']}) to {target}?"})
    approved = str(decision).lower().startswith("approve")
    text = (f"Placement recommendation for {target} APPROVED by a human placement expert and released."
            if approved else f"Placement recommendation for {target} REJECTED by the human reviewer; it was not released.")
    log_line(f"  [HITL] human decision: {decision}")
    return {"placement": {**rec, "released": approved}, "human_decision": str(decision),
            "final_answer": state["final_answer"] + "\n" + text, "trace": [f"placement: human decision = {decision}"]}


def finalize_node(state: OrchestratorState) -> Dict:
    """Emit the final AIMessage for the turn so the conversation memory contains it."""
    msg = AIMessage(content=state["final_answer"])
    log_message("orchestrator->learner", msg)
    return {"messages": [msg], "trace": ["orchestrator: turn complete"]}


def build_orchestrator(checkpointer=None):
    """Compile the full graph with a ``MemorySaver`` (or any other checkpointer)."""
    g = StateGraph(OrchestratorState)
    g.add_node("router", router_node)
    g.add_node("advisor", build_advisor_graph())
    g.add_node("assessor", build_assessor_graph())
    g.add_node("placement_review", placement_review_node)
    g.add_node("finalize", finalize_node)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_by_intent, {"advisor": "advisor", "assessor": "assessor"})
    g.add_edge("advisor", "placement_review")
    g.add_edge("assessor", "finalize")
    g.add_edge("placement_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def thread_config(student_id: str) -> Dict:
    """One unique thread id per student isolates and persists their conversation."""
    return {"configurable": {"thread_id": f"student-{student_id}"}}


def ask(app, student_id: str, text: str, code: str = "", exercise_id: str = ""):
    """Send one learner turn into the graph and return the result (or the interrupt payload)."""
    payload = {"messages": [HumanMessage(content=text)], "student_id": student_id,
               "code_submission": code, "exercise_id": exercise_id}
    return app.invoke(payload, thread_config(student_id))


def resume(app, student_id: str, decision: str):
    """Resume a paused run with the human reviewer's decision."""
    return app.invoke(Command(resume=decision), thread_config(student_id))
