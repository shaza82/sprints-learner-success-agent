# Project charter (one page)
**Problem.** Sprints cannot identify at-risk learners from fragmented LMS data, and the support desk is flooded with repetitive questions.
**Scope.** SQL schema and queries; pandas cleaning; PyTorch risk classifier; LSTM on 5-week quiz sequences; spaCy NER, Gensim Word2Vec vs FastText, TextBlob sentiment; n8n agent; Jupyter integration; report, deck, demo.
**Success criteria.** F1 >= 0.82 for High Risk; n8n latency < 3.5 s; modular scripts; report addresses LSTM hidden state and latent-space validation.
**Risks.** Tiny dataset (25 rows); label leakage via missing quizzes; small curriculum corpus; TextBlob lexicon quirks.
**Assumptions.** Weeks 1-5 map to the four sprint topics; drop-out label is ground truth; the HTTP service runs next to n8n.
