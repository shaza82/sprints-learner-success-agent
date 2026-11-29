"""Pydantic schemas and prompt templates (Sprint 1: prompts + structured output).

``AssessorVerdict`` is the strict JSON contract for the grader: score, feedback_points
and pass_status. ``JudgeReview`` is the contract for the LLM-as-a-judge. Both are
parsed with ``PydanticOutputParser`` so a malformed model reply raises a validation
error instead of leaking bad data into the graph.
"""
import json
from typing import List, Literal

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .config import DATA_DIR


class AssessorVerdict(BaseModel):
    """Structured grading result for one Python submission."""

    score: int = Field(ge=0, le=100, description="points earned over the criteria assessed so far")
    feedback_points: List[str] = Field(min_length=1,
        description="one entry per criterion, formatted '[criterion] +earned/max: explanation'")
    pass_status: Literal["pass", "fail"] = Field(description="'pass' when score >= the rubric pass mark")


class JudgeReview(BaseModel):
    """Structured critique returned by the judge node."""

    approved: bool = Field(description="True only if the verdict satisfies every rubric rule")
    issues: List[str] = Field(default_factory=list, description="what must be fixed before approval")


verdict_parser = PydanticOutputParser(pydantic_object=AssessorVerdict)
judge_parser = PydanticOutputParser(pydantic_object=JudgeReview)


def load_rubric() -> dict:
    """Read the grading rubric (criteria, points, pass mark) from ``data/rubric.json``."""
    return json.loads((DATA_DIR / "rubric.json").read_text(encoding="utf-8"))


def load_exercises() -> dict:
    """Read the exercise catalogue (prompt and expected stdout) from ``data/exercises.json``."""
    return json.loads((DATA_DIR / "exercises.json").read_text(encoding="utf-8"))


GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are the Sprints Assessor. Grade a Python submission using ONLY the evidence from the sandbox run. "
               "Assess exactly the criteria listed in FOCUS. Reply with JSON only.\n{format_instructions}"),
    ("human", "RUBRIC:{rubric}\nEVIDENCE:{evidence}\nFOCUS:{focus}\nCRITIQUE:{critique}"),
])

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a strict reviewer (LLM as a judge). Check the grading verdict against the rubric: every required "
               "criterion must be assessed, the score must equal the sum of earned points, and pass_status must match "
               "the pass mark. Reply with JSON only.\n{format_instructions}"),
    ("human", "RUBRIC:{rubric}\nVERDICT:{verdict}"),
])
