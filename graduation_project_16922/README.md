# Sprints Career & Assessment Orchestrator

A multi-agent system built with **LangGraph + LangChain** for the Sprints.ai learner-success team.
A router sends each learner message to one of two specialist agents:

| Agent | Job | Key techniques |
|---|---|---|
| **Advisor** | Answers learner questions (curriculum, readiness, salary targets, employers) | Agentic RAG (retrieve -> reflect -> rewrite -> retry), ChromaDB, ReAct agent with a parameterised SQLite tool, cited answers |
| **Assessor** | Grades Python submissions against `data/rubric.json` | Sandboxed REPL tool, Pydantic-parsed verdicts, evaluator-optimizer loop (judge node, **max 3 refinements**) |
| **Human gate** | Placement recommendations for tier-1 partners (Fawry) | LangGraph `interrupt` + `Command(resume=...)`; nothing is released before a human approves |

Memory: `MemorySaver` with one thread per student (`thread_id = student-<id>`), so follow-ups such as "what about my second employer?" are answered from the conversation.

## Run it
```bash
pip install -r requirements.txt
python -m src.main                  # all five demo scenarios, human decision auto-approved
python -m src.main --interactive    # you answer approve/reject at the HITL pause
python -m src.main --scenario hitl  # one scenario
pytest -q tests                     # 24 tests
jupyter nbconvert --to notebook --execute --inplace notebooks/evaluator_optimizer_loop.ipynb
```
Outputs: `outputs/run_log.txt` (verbose Human/AI/Tool trace), `outputs/run_output.json`, `outputs/sprints_learner_db.sqlite`, `outputs/chroma_store/`.

By default the system uses a deterministic **offline chat model** (`src/llm.py`) so it runs without keys and is reproducible. If `OPENAI_API_KEY` is set, `get_llm()` uses a hosted model behind the same graph.

## Layout
```
data/        learner CSV (25 rows), rubric.json, exercises.json, 8 curriculum markdown docs
src/config.py        constants: 500/50 chunking, 1000 ms budget, 3 refinements, tier-1 partners
src/tools/           rag_retriever.py, db_queries.py, code_repl.py
src/agents/          advisor_agent.py, assessor_agent.py, orchestrator.py
src/schemas.py       Pydantic verdict/judge models + prompts
tests/               pytest suite (one test per requirement)
notebooks/           executed evaluator-optimizer evaluation
docs/                technical report, deck, demo video, charter, changelog
```

## Requirement map
| Requirement | Where | Test |
|---|---|---|
| Ingest markdown, 500-token chunks / 50 overlap, ChromaDB | `rag_retriever.py` | `test_chunks_are_500_tokens_with_50_overlap`, `test_ingestion_stores_all_chunks` |
| Retrieval under 1 s | `retrieve()` returns `ms`, `within_budget` | `test_retrieval_within_one_second` |
| Pydantic structured output (score, feedback_points, pass_status) | `schemas.py` | `test_verdict_schema_accepts_valid_and_rejects_invalid` |
| SQL tool (parameterised) + "Unable to verify" fallback | `db_queries.py` | `test_sql_tool_*` |
| Sandboxed code REPL tool | `code_repl.py` | `test_repl_*` |
| Router + two agents | `orchestrator.py` | `test_router_sends_questions_and_code_to_different_agents` |
| Agentic RAG with reflection | `advisor_agent.py` | `test_agentic_rag_reformulates_when_context_is_weak` |
| Evaluator-optimizer, cap = 3 | `assessor_agent.py` | `test_evaluator_optimizer_*`, `test_refinement_loop_is_capped...` |
| Multi-turn memory per student | `orchestrator.py` | `test_memory_is_isolated_per_student_thread` |
| HITL for tier-1 partner | `placement_review_node` | `test_tier1_*`, `test_non_tier1_*` |
| Graceful failure | all tools | `test_unrelated_question_gets_unable_to_verify`, `test_repl_failure_*` |
| Docstrings everywhere | all modules | `test_every_function_has_a_docstring` |

## Honest limitations
* The default model is rule-based, not a hosted LLM; answers are assembled from retrieved sentences.
* Tokens are approximated with a regex word/punctuation tokenizer, not a model tokenizer.
* The grader assesses one extra rubric criterion per critique round (by design, to make the optimizer loop observable), so a normal submission uses the full 3 refinements.
* Datasets are small (25 learners, 8 documents).
