"""Lesson 4 - Hybrid search: dense + sparse (BM25), fusion, reranking.

Each point gets two named vectors:
  dense  - 384-d semantic embedding, searched with HNSW
  sparse - BM25 term weights, searched exactly with an inverted index

Run:  python 04_hybrid_search.py
"""

from qdrant_client import models

from common import build_cards_collection, card_text, embed, get_client, show, sparse_doc, sparse_query, step, title

COLLECTION = "l4_cards"
client = get_client()
cards = build_cards_collection(client, COLLECTION, hybrid=True)

title("1. What a sparse vector looks like")
example = sparse_doc("payload index payload filter", avg_len=4)
print("text    : 'payload index payload filter'")
print("indices :", example.indices, " <- one hashed id per distinct term")
print("values  :", [round(v, 3) for v in example.values], " <- BM25 term-frequency weight ('payload' appears twice)")
print("\nIDF is not in these numbers. The collection has modifier=IDF, so Qdrant")
print("tracks how rare each term is and applies it at query time.")
print("sparse config:", client.get_collection(COLLECTION).config.params.sparse_vectors)


def dense(q, limit=5):
    return client.query_points(COLLECTION, query=embed([q])[0], using="dense", limit=limit).points


def sparse(q, limit=5):
    return client.query_points(COLLECTION, query=sparse_query(q), using="sparse", limit=limit).points


def hybrid(q, fusion=models.Fusion.RRF, limit=5):
    # Two prefetches produce candidates; the outer query fuses them. One request.
    return client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=embed([q])[0], using="dense", limit=20),
            models.Prefetch(query=sparse_query(q), using="sparse", limit=20),
        ],
        query=models.FusionQuery(fusion=fusion),
        limit=limit,
    ).points


def compare(q):
    for label, fn in (("dense only", dense), ("sparse only (BM25)", sparse), ("hybrid RRF", hybrid)):
        step(f"{label}: {q!r}")
        show(fn(q, limit=3))


title("2. A query where keywords win")
compare("payload_m")
print("\n'payload_m' is an exact parameter name. BM25 finds the one card that contains")
print("it. The dense model has never seen this token and is guessing.")

title("3. A query where meaning wins")
compare("swap to a new index without the app noticing")
print("\nThe right card (#42, aliases) says 'switch' and 'application', not 'swap' and")
print("'app'. BM25 is distracted by the word 'index'; the dense model is not.")

title("4. RRF vs DBSF - look at the scores")
q = "binary quantization oversampling"
step("RRF: rank-based. Scores are sums of 1/(k + rank), NOT similarities")
show(hybrid(q, models.Fusion.RRF, limit=4))
step("DBSF: normalise each list by its mean/std-dev, then add")
show(hybrid(q, models.Fusion.DBSF, limit=4))
print("\nRRF here: 0.5 = top of one list only (1/(2+0)); 0.75 = 1st in one + 3rd in the")
print("other (1/2 + 1/4). A score_threshold tuned for cosine is meaningless on these.")

title("5. Prefetch also takes filters - hybrid + filter in one request")
flt = models.Filter(must=[models.FieldCondition(key="difficulty", range=models.Range(lte=2))])
q = "how do I save memory?"
hits = client.query_points(
    COLLECTION,
    prefetch=[
        models.Prefetch(query=embed([q])[0], using="dense", limit=20, filter=flt),
        models.Prefetch(query=sparse_query(q), using="sparse", limit=20, filter=flt),
    ],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=4,
    with_payload=["question", "topic", "difficulty"],
).points
show(hits)
print("   difficulties:", [h.payload["difficulty"] for h in hits])

title("6. Multi-stage: retrieve wide with hybrid, rerank with a cross-encoder")
q = "which settings trade accuracy for speed at query time?"
candidates = hybrid(q, limit=10)
step(f"stage 1 - hybrid top 10, showing first 4: {q!r}")
show(candidates[:4])
try:
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    by_id = {c["id"]: c for c in cards}
    scores = reranker.predict([(q, card_text(by_id[p.id])) for p in candidates])
    for p, s in zip(candidates, scores):
        p.score = float(s)
    step("stage 2 - same 10 candidates re-scored by a cross-encoder")
    show(sorted(candidates, key=lambda p: -p.score)[:4])
    print("\nA cross-encoder reads query and document together: more accurate, far")
    print("slower. So it only ever sees the candidates, never the collection.")
except Exception as e:  # model not downloaded / offline
    print(f"   (skipped reranking: {type(e).__name__}: {e})")

print(
    """
Try it yourself
  1. In hybrid(), change the sparse prefetch limit to 1. How does RRF change?
  2. Replace FusionQuery with models.RrfQuery(rrf=models.Rrf(k=60)). Compare scores.
  3. Find one query of your own where dense fails and one where sparse fails."""
)
