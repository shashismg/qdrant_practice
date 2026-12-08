"""Shared helpers for every lesson: client, embeddings, sparse vectors, printing."""

import json
import math
import os
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).parent
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_SIZE = 384


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------
def get_client(require_server: bool = False) -> QdrantClient:
    """Connect to a Qdrant server; fall back to the in-process local mode.

    Local mode (QdrantClient(":memory:")) is a pure-Python re-implementation of
    the API. It is handy for unit tests but always does brute-force search, so
    it cannot demonstrate HNSW, quantization, snapshots or the optimizer.
    """
    try:
        client = QdrantClient(url=QDRANT_URL, timeout=60)
        client.get_collections()
        return client
    except Exception:
        if require_server:
            sys.exit(
                f"This lesson needs a real Qdrant server at {QDRANT_URL}.\n"
                "Start one in another terminal with:  ./start_server.sh"
            )
        print(f"[!] No server at {QDRANT_URL} -> using in-memory local mode.\n")
        return QdrantClient(":memory:")


def reset_collection(client: QdrantClient, name: str, **kwargs) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, **kwargs)


def wait_until_indexed(client: QdrantClient, name: str, min_indexed: int = 0, timeout: float = 300) -> float:
    """Block until the optimizer is done (status green) and HNSW covers at
    least `min_indexed` vectors. Returns the seconds waited."""
    start = time.time()
    while time.time() - start < timeout:
        info = client.get_collection(name)
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= min_indexed:
            return time.time() - start
        time.sleep(0.25)
    print(f"[!] {name}: optimizer not finished after {timeout}s - continuing anyway")
    return time.time() - start


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_cards() -> list[dict]:
    return json.loads((ROOT / "data" / "cards.json").read_text())


def card_text(card: dict) -> str:
    """The text we embed. Question + answer gives the model the most signal."""
    return f"{card['question']} {card['answer']}"


# --------------------------------------------------------------------------
# Dense embeddings
# --------------------------------------------------------------------------
_model = None


def embed(texts: list[str]) -> list[list[float]]:
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(DENSE_MODEL)
    return _model.encode(texts, normalize_embeddings=True).tolist()


# --------------------------------------------------------------------------
# Sparse vectors: BM25 written out by hand, so nothing is hidden
# --------------------------------------------------------------------------
STOPWORDS = set(
    "a an and are as at be but by do does for from how i if in into is it its of on "
    "or so than that the their then there this to was what when where which who why "
    "will with would you your can not".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in STOPWORDS]


def token_id(token: str) -> int:
    """Sparse dimensions are just integers. Hashing avoids keeping a vocabulary."""
    return zlib.crc32(token.encode())


def sparse_doc(text: str, avg_len: float, k1: float = 1.2, b: float = 0.75) -> models.SparseVector:
    """Document side of BM25: the saturating term-frequency part only.

    The IDF part is NOT computed here. The collection is created with
    modifier=IDF, so Qdrant keeps the document frequencies and applies IDF at
    query time. That keeps IDF correct as the collection changes.
    """
    tokens = tokenize(text)
    counts = Counter(tokens)
    norm = k1 * (1 - b + b * len(tokens) / avg_len)
    return models.SparseVector(
        indices=[token_id(t) for t in counts],
        values=[tf * (k1 + 1) / (tf + norm) for tf in counts.values()],
    )


def sparse_query(text: str) -> models.SparseVector:
    tokens = sorted(set(tokenize(text)))
    return models.SparseVector(indices=[token_id(t) for t in tokens], values=[1.0] * len(tokens))


def avg_doc_len(texts: list[str]) -> float:
    return sum(len(tokenize(t)) for t in texts) / len(texts)


# --------------------------------------------------------------------------
# The flashcard collection used by lessons 2, 3, 4, 7 and the capstone
# --------------------------------------------------------------------------
def build_cards_collection(client: QdrantClient, name: str, hybrid: bool = False) -> list[dict]:
    """Create `name` and load all cards. hybrid=True adds a sparse BM25 vector."""
    cards = load_cards()
    texts = [card_text(c) for c in cards]
    dense = embed(texts)

    reset_collection(
        client,
        name,
        vectors_config={"dense": models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE)},
        sparse_vectors_config=(
            {"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)} if hybrid else None
        ),
    )
    avg_len = avg_doc_len(texts)
    points = []
    for card, text, vec in zip(cards, texts, dense):
        vector = {"dense": vec}
        if hybrid:
            vector["sparse"] = sparse_doc(text, avg_len)
        payload = {k: v for k, v in card.items() if k != "id"}
        points.append(models.PointStruct(id=card["id"], vector=vector, payload=payload))
    client.upsert(name, points=points, wait=True)
    return cards


# --------------------------------------------------------------------------
# Synthetic vectors for the index benchmarks (lessons 5 and 6)
# --------------------------------------------------------------------------
def clustered_vectors(n: int, dim: int, clusters: int = 200, spread: float = 1.0, seed: int = 0) -> np.ndarray:
    """Random vectors with cluster structure, like real embeddings have."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(clusters, dim))
    data = centers[rng.integers(0, clusters, size=n)] + spread * rng.normal(size=(n, dim))
    return (data / np.linalg.norm(data, axis=1, keepdims=True)).astype(np.float32)


def recall_at_k(truth: list[list[int]], got: list[list[int]]) -> float:
    """Fraction of the true nearest neighbours that the approximate search found."""
    hits = sum(len(set(t) & set(g)) for t, g in zip(truth, got))
    return hits / sum(len(t) for t in truth)


# --------------------------------------------------------------------------
# Printing
# --------------------------------------------------------------------------
def title(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def step(text: str) -> None:
    print(f"\n--- {text}")


def show(points, field: str = "question", width: int = 62) -> None:
    """Print a ranked list of scored points."""
    if not points:
        print("    (no results)")
    for rank, p in enumerate(points, 1):
        payload = p.payload or {}
        text = str(payload.get(field, payload))[:width]
        score = "" if getattr(p, "score", None) is None else f"{p.score:7.3f}"
        topic = payload.get("topic", "")
        print(f"  {rank:>2}. {score}  #{p.id:<3} {topic:<13} {text}")


def fmt_ms(seconds: float) -> str:
    return f"{seconds * 1000:6.2f} ms"


def is_finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))
