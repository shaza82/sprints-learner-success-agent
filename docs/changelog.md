# Changelog of decisions
1. Loader repairs rows with one surplus empty field (LRN-1008, LRN-1023) and reports other malformed rows.
2. Quiz imputation: learner's own mean; missing flags kept as features.
3. Positive-class weighted loss to reduce false negatives for High Risk.
4. Evaluation: repeated stratified CV (primary), fixed hold-out, synthetic 2,000-row stress test (clearly separate).
5. NLP model call is a Python service because TextBlob/spaCy cannot run inside n8n code nodes; n8n handles orchestration and routing.
6. Router uses polarity plus distress cues; plain questions are not escalated on polarity alone (TextBlob scores 'missing' as negative).
7. RAG retriever returns a fallback message when similarity < 0.85.
8. FastText bucket size reduced to 20,000 (default produced a 400 MB file).
