# Project Charter - Sprints Career & Assessment Orchestrator

**Sponsor:** Sprints.ai Learner Success   **Builder:** Shaza   **Course:** Advanced Agentic AI (graduation project)

## Problem
Learner-success coaches answer the same curriculum, readiness and salary questions repeatedly, grade Python exercises by hand, and must manually vet placements with selective partners.

## Objectives
1. Answer learner questions with cited curriculum passages and verified database facts.
2. Grade code against a written rubric with transparent, criterion-level feedback.
3. Keep humans in control of tier-1 partner placement recommendations.
4. Fail safely: never invent data when a tool or document is missing.

## Scope
In: router, Advisor, Assessor, memory per student, HITL gate, tests, report, demo.
Out: production deployment, authentication, a hosted-LLM evaluation, web UI.

## Success criteria
Retrieval < 1000 ms; chunks 500/50; evaluator loop capped at 3; Fawry recommendations always pause; all tests pass; demo of 3-5 minutes.

## Risks
Offline model limits language quality (mitigated by pluggable `get_llm`); small data (mitigated by clear disclosure); sandbox escape (mitigated by AST screening, isolated subprocess, CPU/memory limits, 5 s timeout).
