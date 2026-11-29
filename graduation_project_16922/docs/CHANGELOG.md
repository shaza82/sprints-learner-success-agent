# Changelog
## 1.0.0 - 2026-11-29
- Rebuilt from scratch with original code and original curriculum documents.
- Added Advisor (Agentic RAG, reflection, ReAct SQL tool), Assessor (sandbox, judge, 3-refinement cap), router, MemorySaver threads, HITL interrupt for Fawry.
- Added 24 pytest tests, executed evaluator-optimizer notebook, run log, technical report, deck and demo video.
- Fixes during development: REPL CPU-limit kills now surface as `ReplUnavailable`; rewrite loop uses a `rag_stop` flag; placement node reads the last human message; sentence selection uses whole-word IDF scoring; off-topic queries end in "Unable to verify".
