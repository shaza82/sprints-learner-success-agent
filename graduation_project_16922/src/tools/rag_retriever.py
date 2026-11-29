"""Document ingestion and retrieval over ChromaDB (Sprint 1 ingestion, Sprint 2 RAG).

Pipeline: load markdown -> split into 500-token windows with 50-token overlap ->
embed -> upsert into a persistent ChromaDB collection. Retrieval is timed against
the 1000 ms budget from the acceptance criteria.

"Token" here is a regex token (a word or a single punctuation mark). It is a
transparent approximation of model tokens, chosen so the pipeline has no network
or tokenizer-download dependency; the splitter works on any ``tokenize`` function.
"""
import hashlib
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from langchain_core.documents import Document

from ..config import (CHROMA_DIR, CHUNK_OVERLAP, CHUNK_TOKENS, COLLECTION, DOCS_DIR,
                      RETRIEVAL_BUDGET_MS, UNABLE_TO_VERIFY)

_TOKEN = re.compile(r"\w+|[^\w\s]")
_STOP = {"the", "a", "an", "of", "to", "and", "is", "in", "it", "for", "on", "as", "are", "be", "by",
         "with", "that", "this", "or", "at", "from", "do", "does", "i", "my", "me", "what", "how", "can"}
DIM = 384


def tokenize_spans(text: str) -> List[Tuple[int, int]]:
    """Return (start, end) character spans of every regex token in ``text``."""
    return [m.span() for m in _TOKEN.finditer(text)]


def split_text(text: str, size: int = CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Cut ``text`` into windows of ``size`` tokens that share ``overlap`` tokens.

    Chunks are exact substrings of the source so nothing is rewritten. The window
    advances by ``size - overlap`` tokens, which repeats the tail of one chunk at
    the head of the next (so boundary sentences stay retrievable).
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    spans = tokenize_spans(text)
    if not spans:
        return []
    step = size - overlap
    chunks, start = [], 0
    while start < len(spans):
        window = spans[start:start + size]
        chunks.append(text[window[0][0]:window[-1][1]])
        if start + size >= len(spans):
            break
        start += step
    return chunks


def count_tokens(text: str) -> int:
    """Number of regex tokens in ``text``."""
    return len(tokenize_spans(text))


class HashingEmbedding(EmbeddingFunction[Documents]):
    """Offline embedding: signed feature hashing of unigrams and bigrams, L2-normalised.

    A small, deterministic stand-in for a hosted embedding model, so ingestion and
    retrieval run without network access. Swapping in OpenAIEmbeddings only needs a
    different ``embedding_function`` when the collection is created.
    """

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "sprints-hashing-embedding"

    def get_config(self) -> Dict:
        return {"dim": DIM}

    @staticmethod
    def build_from_config(config: Dict) -> "HashingEmbedding":
        return HashingEmbedding()

    @staticmethod
    def _vec(text: str) -> List[float]:
        words = [w for w in re.findall(r"\w+", text.lower()) if w not in _STOP]
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        v = [0.0] * DIM
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % DIM] += 1.0 if (h >> 100) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def __call__(self, input: Documents) -> Embeddings:
        return [self._vec(t) for t in input]


def load_documents(docs_dir: Path = DOCS_DIR) -> List[Document]:
    """Load every ``*.md`` curriculum file as a LangChain ``Document`` with its source name."""
    return [Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
            for p in sorted(docs_dir.glob("*.md"))]


def get_collection(path: Path = CHROMA_DIR):
    """Open (or create) the persistent ChromaDB collection used by the advisor."""
    client = chromadb.PersistentClient(path=str(path))
    return client.get_or_create_collection(COLLECTION, embedding_function=HashingEmbedding(),
                                           metadata={"hnsw:space": "cosine"})


def ingest(docs_dir: Path = DOCS_DIR, path: Path = CHROMA_DIR) -> Dict[str, int]:
    """Run the full ingestion pipeline and return simple statistics.

    Ids are ``<file>::<chunk-index>`` so re-running updates the same rows instead of
    duplicating them.
    """
    col = get_collection(path)
    ids, texts, metas = [], [], []
    for doc in load_documents(docs_dir):
        for i, chunk in enumerate(split_text(doc.page_content)):
            ids.append(f"{doc.metadata['source']}::{i}")
            texts.append(chunk)
            metas.append({"source": doc.metadata["source"], "chunk": i, "tokens": count_tokens(chunk)})
    col.upsert(ids=ids, documents=texts, metadatas=metas)
    return {"documents": len(load_documents(docs_dir)), "chunks": len(ids), "stored": col.count()}


def retrieve(query: str, k: int = 6, min_similarity: float = 0.06) -> Dict:
    """Search the vector store and report latency.

    Returns ``{"chunks", "sources", "similarities", "ms", "within_budget", "error"}``.
    Never raises: on any store error the caller gets ``error`` set and no chunks, so
    the graph can fall back to the "Unable to verify" answer.
    """
    t0 = time.perf_counter()
    try:
        col = get_collection()
        res = col.query(query_texts=[query], n_results=k)
        sims = [round(1 - d, 3) for d in res["distances"][0]]
        keep = [(doc, meta["source"], s) for doc, meta, s in zip(res["documents"][0], res["metadatas"][0], sims) if s >= min_similarity]
        ms = (time.perf_counter() - t0) * 1000
        return {"chunks": [x[0] for x in keep], "sources": [x[1] for x in keep], "similarities": [x[2] for x in keep],
                "ms": round(ms, 1), "within_budget": ms <= RETRIEVAL_BUDGET_MS, "error": None}
    except Exception as exc:  # noqa: BLE001 - tool boundary: degrade, don't crash
        return {"chunks": [], "sources": [], "similarities": [], "ms": 0.0, "within_budget": False,
                "error": f"{UNABLE_TO_VERIFY}: vector store error ({exc})"}


def keyword_overlap(query: str, chunks: List[str]) -> float:
    """Share of the query's content words that appear in the retrieved text (0..1)."""
    words = {w for w in re.findall(r"\w+", query.lower()) if w not in _STOP and len(w) > 2}
    if not words:
        return 0.0
    blob = " ".join(chunks).lower()
    return sum(w in blob for w in words) / len(words)
