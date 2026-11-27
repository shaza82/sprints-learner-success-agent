# Sprints AI-Powered Learner Success Agent (Capstone)

End-to-end solution for the Sprints graduation brief: SQL (Sprint 1), PyTorch classifier (Sprint 2), LSTM + latent space (Sprint 3), NLP + n8n agent (Sprint 4).

## Layout
| Path | Purpose |
|---|---|
| `data/` | starter CSV, SQLite database `sprints_analytics.db`, `processed_embeddings.bin` (Word2Vec vectors) |
| `database/` | `setup_and_queries.sql` (schema + 5 analytical queries), `schema_design.erd` (ERD source) |
| `models/` | `risk_classifier.pth`, `sequence_predictor.pth`, `word2vec.model`, `fasttext.model` |
| `notebooks/` | three executed notebooks (outputs included) |
| `n8n_workflows/` | `learner_success_agent.json` (import into n8n) |
| `scripts/` | modular code: `db_utils.py` (DB), `features.py` (pandas), `models_def.py` (PyTorch), `nlp_pipeline.py` (NLP), `train_pytorch.py`, `agent_service.py`, `build_database.py` |
| `docs/` | evaluation report PDF, presentation (PDF + PPTX), ERD and architecture images, demo walkthrough MP4 |
| `outputs/` | metrics, latency measurements, agent parameters, figures |

## Reproduce
```bash
pip install torch pandas numpy matplotlib scikit-learn gensim spacy textblob nbclient
python -m spacy download en_core_web_sm
python scripts/build_database.py        # builds data/sprints_analytics.db and runs the SQL queries
python scripts/train_pytorch.py         # trains and evaluates the PyTorch models
python scripts/nlp_pipeline.py          # NER, Word2Vec/FastText, routing evaluation
python scripts/agent_service.py         # NLP service on 127.0.0.1:5055 (used by n8n)
```
Import `n8n_workflows/learner_success_agent.json` into n8n and activate it. The HTTP Request node calls
`http://host.docker.internal:5055/analyze` (for n8n running in Docker); change it to `http://127.0.0.1:5055/analyze`
when n8n runs directly on the same machine. Test: `POST /webhook/learner-query {"learner_id":"LRN-1","query":"..."}`.

## Results (see `docs/Sprints_Model_Evaluation_Report.pdf`)
* Risk classifier F1 (High Risk): 0.93 in repeated stratified CV on the real 25 learners; 0.86 on a fixed 8-learner hold-out; 0.99 on a 2,000-row synthetic stress test.
* LSTM (5-week sequence -> project pass): F1 0.90 in CV (23 learners).
* n8n workflow latency (50 real requests): mean 61 ms, p95 85 ms, max 173 ms (budget 3,500 ms).

## Honest limitations
The supplied CSV has 25 rows (the deck says 2,000); the synthetic set is a stress test only; the missing-quiz feature partly encodes the outcome; the recorded discovery-call MP3 was not reviewed; the demo MP4 is a rendered walkthrough of real outputs, not a live recording.
