"""Lesson 2 - Semantic search: embed text, store it, query it.

The dataset is data/cards.json: 50 Qdrant interview questions with answers.
Every search you run here is also revision.

Run:  python 02_semantic_search.py
"""

from qdrant_client import models

from common import DENSE_MODEL, DENSE_SIZE, build_cards_collection, embed, get_client, show, step, title

COLLECTION = "l2_cards"
client = get_client()

title("1. Ingest: text -> embedding -> point")
cards = build_cards_collection(client, COLLECTION)
print(f"model      : {DENSE_MODEL} ({DENSE_SIZE} dimensions, cosine)")
print(f"collection : {COLLECTION} with {client.count(COLLECTION, exact=True).count} points")
print("each point : id = card id, vector 'dense' = embed(question + answer), payload = the card")
# Look inside common.build_cards_collection - it is ~20 lines and is the whole
# ingestion pipeline: embed in one batch, build PointStructs, upsert.


def search(text: str, **kwargs):
    # The query MUST be embedded with the same model as the documents.
    return client.query_points(COLLECTION, query=embed([text])[0], using="dense", **kwargs).points


title("2. Meaning, not keywords")
q = "swap to a new index without the app noticing"
step(f"query: {q!r}")
show(search(q, limit=4))
print("\nThe top card talks about 'aliases' and 'zero-downtime reindexing'. It never")
print("says 'swap' or 'noticing'. The embedding matched the idea, not the words.")

title("3. Controlling what comes back")
q = "how do I back up my data?"
step("with_payload=['topic'] - fetch only the fields you need (payloads can be big)")
for p in search(q, limit=2, with_payload=["topic"]):
    print("  ", p.id, round(p.score, 3), p.payload)

step("with_vectors=True - also return the stored vector")
p = search(q, limit=1, with_vectors=True)[0]
print(f"   id={p.id} vector['dense'] has {len(p.vector['dense'])} floats, first 4: {[round(x, 3) for x in p.vector['dense'][:4]]}")

title("4. score_threshold: let 'no good answer' return nothing")
for q in ("how does HNSW work?", "best pizza toppings in Naples"):
    hits = search(q, limit=3, score_threshold=0.35)
    step(f"query: {q!r}  ->  {len(hits)} hits above 0.35")
    show(hits)
print("\nWithout a threshold the pizza query would still return its 3 'nearest' cards.")
print("Nearest does not mean relevant. In RAG this is how you get confident nonsense.")

title("5. Search by an existing point id ('more like this')")
step("query=9  (the 'How does HNSW work?' card) - no embedding call needed")
show(client.query_points(COLLECTION, query=9, using="dense", limit=4).points)
print("\nThe point itself is excluded automatically.")

title("6. Batch several searches in one round trip")
queries = ["what is quantization", "how to do multitenancy", "what is a payload index"]
responses = client.query_batch_points(
    COLLECTION,
    requests=[models.QueryRequest(query=v, using="dense", limit=1, with_payload=True) for v in embed(queries)],
)
for q, r in zip(queries, responses):
    print(f"   {q!r:32} -> #{r.points[0].id} {r.points[0].payload['question'][:45]}")

print(
    """
Try it yourself
  1. Change card_text() in common.py to embed only the question. Re-run. Which
     queries get worse, and why?
  2. Find a threshold that separates on-topic from off-topic queries. Is 0.35
     still right if you switch to a different embedding model?
  3. Ask a question in another language. Does this model handle it?"""
)
