"""NLP preprocessing: NER (spaCy), embeddings (Gensim), sentiment (TextBlob), RAG retrieval."""
import re
from pathlib import Path

import numpy as np
import spacy
from gensim.models import FastText, Word2Vec
from spacy.pipeline import EntityRuler
from textblob import TextBlob

ROOT = Path(__file__).resolve().parent.parent

CURRICULUM_TERMS = [
    "PyTorch", "SQL", "pandas", "Matplotlib", "NumPy", "LSTM", "forget gate", "gradient descent",
    "Gensim", "Word2Vec", "FastText", "n8n", "spaCy", "NLTK", "TextBlob", "Jupyter", "RAG",
    "supervised learning", "generative AI", "Deep Learning", "SQL Advanced", "HTTP node",
    "missing data", "sentiment analysis", "Capstone", "deep learning", "tensors",
]

# Small curriculum corpus used to train the embeddings: module descriptions written from the
# bootcamp syllabus named in the brief (Sprint 1-4) plus the learner forum text.
CURRICULUM_CORPUS = [
    "sql joins combine tables and sql advanced covers window functions and aggregations",
    "pandas dataframes handle missing data with imputation and cleaning of csv files",
    "matplotlib creates line charts bar charts and histograms to visualize trends",
    "numpy arrays provide fast vectorized math for machine learning",
    "supervised learning trains a classifier on labelled data to predict a target",
    "gradient descent minimizes the loss by updating weights with the learning rate",
    "a feed forward neural network stacks linear layers with activation functions",
    "pytorch tensors store data and autograd computes gradients for training",
    "deep learning models need more data and compute than traditional machine learning",
    "an lstm uses a forget gate to discard old information and keep long term memory",
    "the vanishing gradient problem makes simple recurrent networks forget early inputs",
    "the hidden state and cell state carry information across the time steps of a sequence",
    "nltk provides tokenization stopword removal stemming and lemmatization",
    "spacy performs named entity recognition to extract dates and module names from text",
    "textblob scores the sentiment polarity of a sentence between negative and positive",
    "gensim trains word2vec embeddings that place similar words close together in vector space",
    "fasttext uses character n grams so it can build vectors for rare and misspelled words",
    "word2vec skip gram predicts context words while cbow predicts the center word",
    "generative ai models create text and a rag pipeline retrieves documents before answering",
    "n8n workflows connect an http node to sentiment analysis and routing logic",
    "an agent perceives the learner query then reasons and routes negative tickets to a human operator",
    "jupyter notebooks combine code charts and explanations in one document",
    "learners ask about the submission link the deadline and the capstone extension",
    "the forum feedback shows learners struggling with pytorch math and gradient descent",
    "the support desk answers curriculum questions about sql pandas lstm and n8n",
]


def build_ner():
    """spaCy pipeline: statistical NER (dates) + rule-based curriculum module recognizer."""
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    ruler.add_patterns([{"label": "MODULE", "pattern": [{"LOWER": t.lower().split()[0]}] +
                         [{"LOWER": w.lower()} for w in t.split()[1:]]} for t in CURRICULUM_TERMS])
    return nlp


def extract_entities(nlp, text):
    """Return curriculum modules and dates found in unstructured forum feedback."""
    doc = nlp(text)
    modules = sorted({e.text for e in doc.ents if e.label_ == "MODULE"}, key=str.lower)
    dates = sorted({e.text for e in doc.ents if e.label_ == "DATE"})
    return {"modules": modules, "dates": dates}


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def train_embeddings(extra_texts=()):
    sentences = [tokenize(s) for s in list(CURRICULUM_CORPUS) + list(extra_texts)]
    w2v = Word2Vec(sentences, vector_size=50, window=4, min_count=1, sg=1, epochs=300, seed=1, workers=1)
    ft = FastText(sentences, vector_size=50, window=4, min_count=1, sg=1, epochs=300, seed=1, workers=1,
                  min_n=3, max_n=5, bucket=20000)
    return w2v, ft


def sentiment(text):
    """TextBlob polarity in [-1, 1] and subjectivity in [0, 1]."""
    s = TextBlob(text).sentiment
    return float(s.polarity), float(s.subjectivity)


NEGATIVE_CUES = {"quit", "quitting", "dropping", "drop", "worst", "lost", "confusing", "struggling",
                 "behind", "falling", "cannot", "failing", "crashing", "overwhelmed"}
NEGATIVE_PHRASES = ("not for me", "too fast", "miss the deadline", "missed the deadline", "keep up",
                    "none of the code", "completely lost", "continue the program")


def route_ticket(text, threshold=-0.05):
    """Deliberative agent: weigh sentiment evidence AND explicit distress cues before routing.

    Escalate to a human when polarity is clearly negative, or when the message contains an
    explicit distress cue while polarity is not clearly positive. Otherwise answer via RAG."""
    pol, subj = sentiment(text)
    cues = sorted(set(tokenize(text)) & NEGATIVE_CUES)
    cues += [p for p in NEGATIVE_PHRASES if p in text.lower()]
    is_plain_question = text.strip().endswith("?") and not cues and pol > -0.3
    escalate = (pol < threshold and not is_plain_question) or (bool(cues) and pol < 0.5)
    return {"polarity": round(pol, 3), "subjectivity": round(subj, 3), "cues": cues,
            "route": "human_operator" if escalate else "rag_answer"}


class FaqRetriever:
    """Tiny RAG retriever: cosine similarity over averaged Word2Vec vectors of FAQ entries."""

    def __init__(self, w2v, faq):
        self.w2v, self.faq = w2v, faq
        self.matrix = np.stack([self._vec(q + " " + a) for q, a in faq])

    def _vec(self, text):
        vecs = [self.w2v.wv[t] for t in tokenize(text) if t in self.w2v.wv]
        v = np.mean(vecs, axis=0) if vecs else np.zeros(self.w2v.vector_size)
        return v / (np.linalg.norm(v) + 1e-9)

    MIN_SCORE = 0.85  # below this the best FAQ entry is not a trustworthy match

    def answer(self, query):
        sims = self.matrix @ self._vec(query)
        i = int(np.argmax(sims))
        if sims[i] < self.MIN_SCORE:
            return {"answer": "Thanks for your message. No FAQ entry matches it, so it has been logged "
                              "for the support team.", "matched_question": None, "score": float(sims[i])}
        return {"answer": self.faq[i][1], "matched_question": self.faq[i][0], "score": float(sims[i])}


FAQ = [
    ("Where do I find the submission link for an assignment?",
     "Open the assignment page in the learning platform; the submission link is under the task description."),
    ("How do I handle missing data with pandas?",
     "Use isna() to find gaps, then fillna() with a mean or median, or dropna() when rows are unusable."),
    ("Can I use spaCy instead of NLTK?",
     "Yes. Both are allowed; spaCy is recommended for named entity recognition."),
    ("My n8n workflow fails on the HTTP node. What should I check?",
     "Check the URL, method and JSON body of the HTTP node, and that the target service is running."),
    ("When are the final project grades released?",
     "Grades are released after the review period; you will be notified by email."),
    ("Can someone explain the forget gate in an LSTM?",
     "The forget gate outputs values between 0 and 1 that decide how much of the old cell state to keep."),
]


def main():
    import json, sys
    sys.path.insert(0, str(Path(__file__).parent))
    from build_database import build
    from db_utils import fetch_learner_rows
    conn, _ = build()
    rows = fetch_learner_rows(conn)
    texts = [r["forum_feedback_text"] for r in rows]
    w2v, ft = train_embeddings(texts)
    w2v.save(str(ROOT / "models" / "word2vec.model"))
    w2v.wv.save_word2vec_format(str(ROOT / "data" / "processed_embeddings.bin"), binary=True)
    ft.save(str(ROOT / "models" / "fasttext.model"))
    nlp = build_ner()
    report = {"entities": {}, "routing": [], "similar": {}, "oov_demo": {}}
    for r in rows:
        report["entities"][r["learner_id"]] = extract_entities(nlp, r["forum_feedback_text"])
        rt = route_ticket(r["forum_feedback_text"])
        report["routing"].append({"learner_id": r["learner_id"], "dropped_out": r["dropped_out"], **rt})
    for w in ["lstm", "pytorch", "sentiment"]:
        report["similar"][w] = [(a, round(b, 3)) for a, b in w2v.wv.most_similar(w, topn=4)]
    typo = "pytorchh"
    report["oov_demo"] = {"word": typo, "in_word2vec": typo in w2v.wv,
                          "fasttext_neighbours": [(a, round(b, 3)) for a, b in ft.wv.most_similar(typo, topn=3)]}
    tp = sum(1 for x in report["routing"] if x["dropped_out"] and x["route"] == "human_operator")
    esc = sum(1 for x in report["routing"] if x["route"] == "human_operator")
    pos = sum(1 for x in report["routing"] if x["dropped_out"])
    report["escalation"] = {"escalated": esc, "dropouts": pos, "dropouts_escalated": tp}
    (ROOT / "outputs" / "nlp_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("similar", "oov_demo", "escalation")}, indent=1))


if __name__ == "__main__":
    main()
