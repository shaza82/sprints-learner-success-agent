"""Local NLP microservice called by the n8n HTTP Request node.

POST /analyze  {"learner_id": "...", "query": "..."}  ->  sentiment, entities, route, RAG answer
Run:  python scripts/agent_service.py   (listens on 127.0.0.1:5055)
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gensim.models import Word2Vec
from nlp_pipeline import FAQ, FaqRetriever, build_ner, extract_entities, route_ticket

ROOT = Path(__file__).resolve().parent.parent
W2V = Word2Vec.load(str(ROOT / "models" / "word2vec.model"))
RETRIEVER = FaqRetriever(W2V, FAQ)
NER = build_ner()


def analyze(payload):
    t0 = time.perf_counter()
    query = str(payload.get("query", "")).strip()
    if not query:
        return {"error": "query is required"}, 400
    decision = route_ticket(query)
    result = {"learner_id": payload.get("learner_id"), "query": query, **decision,
              "entities": extract_entities(NER, query)}
    if decision["route"] == "rag_answer":
        result["rag"] = RETRIEVER.answer(query)
    else:
        result["message"] = "Escalated to a human operator (negative sentiment / distress cue)."
    result["processing_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return result, 200


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/analyze":
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            result, code = analyze(body)
        except json.JSONDecodeError:
            result, code = {"error": "invalid JSON"}, 400
        data = json.dumps(result).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Agent service listening on http://127.0.0.1:5055")
    HTTPServer(("127.0.0.1", 5055), Handler).serve_forever()
