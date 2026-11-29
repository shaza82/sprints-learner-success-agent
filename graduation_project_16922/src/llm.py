"""Chat-model factory.

The orchestrator is written against LangChain's ``BaseChatModel`` interface, so a
hosted model can be dropped in. When ``OPENAI_API_KEY`` is present (and
``langchain-openai`` is installed) ``get_llm`` returns ``ChatOpenAI``; otherwise it
returns ``OfflineChatModel``, a deterministic rule-based model that speaks the same
protocol (AIMessage, tool calls, JSON for structured output). That keeps the demo
reproducible without network access or paid tokens, and keeps unit tests stable.
"""
import ast
import json
import os
import re
import uuid
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ASSESS_WORDS = ("grade", "assess", "review my code", "check my code", "evaluate", "def ", "print(")
ADVISE_WORDS = ("module", "salary", "placement", "advice", "what should", "how do", "explain", "career", "learn")


class OfflineChatModel(BaseChatModel):
    """Deterministic stand-in for an LLM, selected by ``role``.

    roles: ``router`` (intent label), ``react`` (SQL tool-calling), ``grader`` (JSON
    verdict), ``judge`` (JSON critique) and ``rewriter`` (query reformulation).
    """

    role: str = "router"

    @property
    def _llm_type(self) -> str:
        return f"sprints-offline-{self.role}"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "OfflineChatModel":
        """Tools are resolved by name in ``_react``; binding keeps the LangChain API."""
        return self

    # ------------------------------------------------------------------ roles
    def _router(self, text: str) -> AIMessage:
        low = text.lower()
        if "```" in text or any(w in low for w in ASSESS_WORDS[:3]) or re.search(r"\bdef \w+\(", text):
            return AIMessage(content="assess")
        return AIMessage(content="advise")

    def _react(self, messages: List[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content=f"Learner record retrieved: {last.content}")
        text = " ".join(str(m.content) for m in messages if isinstance(m, HumanMessage))
        match = re.search(r"SPR-\d{4}", text)
        if not match:
            return AIMessage(content=f"{'Unable to verify'}: no learner id was supplied.")
        call = {"name": "lookup_learner", "args": {"learner_id": match.group(0)}, "id": f"call_{uuid.uuid4().hex[:8]}"}
        return AIMessage(content="", tool_calls=[call])

    def _rewriter(self, text: str) -> AIMessage:
        expansions = {
            "memory": "MemorySaver checkpointer thread id",
            "forget": "context amnesia MemorySaver checkpointer thread id",
            "session": "thread id multi-turn conversation state",
            "salary": "target salary EGP partner tier",
            "low score": "grading rubric criteria points",
            "grade": "grading rubric criteria points",
            "approve": "interrupt human in the loop",
            "loop": "evaluator optimizer",
            "chunk": "chunking overlap tokens ChromaDB",
            "route": "StateGraph conditional edge router",
            "tool": "ReAct tool SQL Python REPL",
            "fawry": "tier-1 partner human approval placement recommendation",
            "policy": "handbook placement partners tiers readiness",
            "placement": "tier-1 partner human approval placement recommendation readiness",
            "module": "completed modules readiness status track",
        }
        extra = [v for k, v in expansions.items() if k in text.lower()]
        return AIMessage(content=(text + " " + " ".join(extra)).strip())  # unknown topics are left unchanged


    # ------------------------------------------------- grader / judge (JSON)
    @staticmethod
    def _field(text: str, name: str) -> str:
        """Extract the value of ``NAME:`` from the structured human prompt."""
        m = re.search(rf"{name}:(.*?)(?=\n[A-Z]+:|\Z)", text, re.S)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _score_criterion(name: str, ev: dict) -> tuple:
        """Return (earned, max, explanation) for one rubric criterion from sandbox evidence."""
        code, stdout, err = ev.get("code", ""), ev.get("stdout", ""), ev.get("error", "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            tree = None
        if name == "correctness":
            if err:
                return 0, 60, f"the program crashed ({err}); fix this before anything else"
            if stdout == ev.get("expected_stdout"):
                return 60, 60, f"output '{stdout}' matches the expected output"
            return 20, 60, f"output '{stdout}' differs from the expected '{ev.get('expected_stdout')}'"
        if name == "error_handling":
            if tree is not None and any(isinstance(n, ast.Try) for n in ast.walk(tree)):
                return 15, 15, "uses try/except around the risky step"
            if err:
                return 0, 15, "no error handling and the run raised an exception"
            return 10, 15, "runs cleanly but has no try/except for bad input"
        if name == "readability":
            documented = tree is not None and (ast.get_docstring(tree) or any(ast.get_docstring(n) for n in ast.walk(tree)
                         if isinstance(n, (ast.FunctionDef, ast.ClassDef))) or "#" in code)
            return (15, 15, "has a docstring or comments explaining intent") if documented else (7, 15, "add a docstring or comments")
        if name == "efficiency":
            depth = 0
            def walk(node, d):
                nonlocal depth
                for ch in ast.iter_child_nodes(node):
                    nd = d + 1 if isinstance(ch, (ast.For, ast.While)) else d
                    depth = max(depth, nd)
                    walk(ch, nd)
            if tree is not None:
                walk(tree, 0)
            return (10, 10, "single clear pass over the data") if depth <= 1 else (4, 10, "nested loops; try a single pass")
        return 0, 0, "unknown criterion"

    def _grader(self, text: str) -> AIMessage:
        """First pass scores FOCUS; each critique round widens FOCUS by the first outstanding criterion."""
        ev = json.loads(self._field(text, "EVIDENCE"))
        focus = json.loads(self._field(text, "FOCUS"))
        critique = self._field(text, "CRITIQUE")
        rubric = json.loads(self._field(text, "RUBRIC"))
        names = [c["name"] for c in rubric["criteria"]]
        missing = [n for n in names if n in critique and n not in focus]
        if missing:
            focus = focus + missing[:1]  # one improvement per refinement round (keeps the loop observable)
        total, points = 0, []
        for n in names:
            if n in focus:
                got, mx, why = self._score_criterion(n, ev)
                total += got
                points.append(f"[{n}] +{got}/{mx}: {why}")
        out = {"score": total, "feedback_points": points, "pass_status": "pass" if total >= rubric["pass_mark"] else "fail"}
        return AIMessage(content=json.dumps(out))

    def _judge(self, text: str) -> AIMessage:
        """Rubric review: coverage of required criteria, score arithmetic, pass/fail consistency."""
        rubric = json.loads(self._field(text, "RUBRIC"))
        verdict = json.loads(self._field(text, "VERDICT"))
        issues, earned = [], 0
        covered = {}
        for fp in verdict["feedback_points"]:
            m = re.match(r"\[(\w+)\] \+(\d+)/(\d+):", fp)
            if m:
                covered[m.group(1)] = int(m.group(2))
                earned += int(m.group(2))
        for c in rubric["criteria"]:
            if c["required"] and c["name"] not in covered:
                issues.append(f"required criterion '{c['name']}' was not assessed")
        if earned != verdict["score"]:
            issues.append(f"score {verdict['score']} does not equal the sum of earned points {earned}")
        expected = "pass" if verdict["score"] >= rubric["pass_mark"] else "fail"
        if verdict["pass_status"] != expected:
            issues.append(f"pass_status should be '{expected}' for score {verdict['score']}")
        return AIMessage(content=json.dumps({"approved": not issues, "issues": issues}))

    # --------------------------------------------------------------- dispatch
    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        text = str(messages[-1].content) if messages else ""
        if self.role == "router":
            msg = self._router(text)
        elif self.role == "react":
            msg = self._react(messages)
        elif self.role == "rewriter":
            msg = self._rewriter(text)
        elif self.role == "grader":
            msg = self._grader(text)
        elif self.role == "judge":
            msg = self._judge(text)
        else:
            msg = AIMessage(content=text)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def get_llm(role: str) -> BaseChatModel:
    """Return a hosted model when configured, otherwise the offline model."""
    if os.getenv("OPENAI_API_KEY"):
        try:  # pragma: no cover - requires network and a key
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=os.getenv("SPRINTS_MODEL", "gpt-4o-mini"), temperature=0)
        except ImportError:
            pass
    return OfflineChatModel(role=role)
