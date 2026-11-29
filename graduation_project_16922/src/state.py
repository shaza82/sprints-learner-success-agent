"""Global graph state shared by the orchestrator and both worker agents.

LangGraph passes one dictionary through every node; declaring it as a ``TypedDict``
documents each key. ``messages`` uses the ``add_messages`` reducer (Sprint 2: state
and reducers) and ``trace`` uses ``operator.add`` so each node can append audit lines.
"""
import operator
from typing import Annotated, Any, Dict, List, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class OrchestratorState(TypedDict, total=False):
    """Everything the Sprints orchestrator needs to remember during one run."""

    # --- conversation (Agentic Protocol: Human/AI/Tool messages) ---
    messages: Annotated[List[BaseMessage], add_messages]
    student_id: str
    intent: str                      # "advise" | "assess" (set by the router)
    code_submission: str             # Python snippet to grade
    exercise_id: str                 # which exercise the snippet answers

    # --- Advisor / Agentic RAG ---
    query: str                       # current (possibly reformulated) search query
    context: List[str]               # retrieved curriculum chunks
    context_sources: List[str]
    retrieval_ms: float
    rag_attempts: int
    context_ok: bool
    rag_stop: bool                   # True when reformulation cannot help
    profile: Dict[str, Any]          # row from the learner SQLite DB
    advice: str

    # --- Assessor / Evaluator-Optimizer ---
    repl_result: Dict[str, Any]
    verdict: Dict[str, Any]          # AssessorVerdict as a dict
    judge: Dict[str, Any]            # {approved: bool, issues: [...]}
    refinements: int
    graded_ok: bool

    # --- Human in the loop ---
    placement: Dict[str, Any]
    human_decision: str

    # --- output ---
    final_answer: str
    trace: Annotated[List[str], operator.add]
