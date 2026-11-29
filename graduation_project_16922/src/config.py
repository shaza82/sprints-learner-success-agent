"""Central settings for the Sprints Career & Assessment Orchestrator.

Every constant that the acceptance criteria mention (chunk size, overlap, latency
budget, refinement cap, tier-1 partners) lives here so that it is changed in one
place and imported everywhere (Sprint 1 ingestion and Sprint 2 graph logic).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "curriculum_docs"
CSV_PATH = DATA_DIR / "sprints_learner_db.csv"
SQLITE_PATH = ROOT / "outputs" / "sprints_learner_db.sqlite"
CHROMA_DIR = ROOT / "outputs" / "chroma_store"
RUN_LOG = ROOT / "outputs" / "run_log.txt"

CHUNK_TOKENS = 500          # requirement: 500-token chunks
CHUNK_OVERLAP = 50          # requirement: 50-token overlap
RETRIEVAL_BUDGET_MS = 1000  # acceptance criterion: retrieval within 1000 ms
MAX_REFINEMENTS = 3         # acceptance criterion: evaluator-optimizer halts after 3
MAX_RAG_ATTEMPTS = 3        # self-reflection retries before answering with what we have
TIER1_PARTNERS = {"fawry"}  # placements here need human sign-off (HITL)
UNABLE_TO_VERIFY = "Unable to verify"
COLLECTION = "sprints_curriculum"
