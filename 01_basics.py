"""Lesson 1 - Collections, points, distance metrics, CRUD.

No embedding model here. The vectors are 2-D and written by hand so you can
check every score with a calculator.

Run:  python 01_basics.py
"""

from qdrant_client import models

from common import get_client, reset_collection, step, title

client = get_client()

# Three stored vectors and one query, all in 2-D.
#   A points the same way as the query but is very long.
#   B is right next to the query but at a slightly different angle.
#   C points the same way as the query but is short.
QUERY = [1.0, 1.0]
POINTS = [
    models.PointStruct(id=1, vector=[10.0, 10.0], payload={"name": "A", "note": "same direction, long"}),
    models.PointStruct(id=2, vector=[1.0, 0.8], payload={"name": "B", "note": "closest in space"}),
    models.PointStruct(id=3, vector=[0.5, 0.5], payload={"name": "C", "note": "same direction, short"}),
]

title("1. The distance metric decides who is 'nearest'")
print(f"query = {QUERY}")
for distance in (models.Distance.COSINE, models.Distance.DOT, models.Distance.EUCLID):
    name = f"l1_{distance.value.lower()}"
    # A collection fixes the vector size and the metric up front.
    reset_collection(client, name, vectors_config=models.VectorParams(size=2, distance=distance))
    client.upsert(name, points=POINTS, wait=True)

    hits = client.query_points(name, query=QUERY, limit=3).points
    step(f"{distance.value}")
    for h in hits:
        print(f"   {h.payload['name']}  score={h.score:8.3f}   ({h.payload['note']})")

print(
    """
What to notice
  Cosine : A and C tie at 1.0 - only the angle matters, length is ignored.
  Dot    : A wins by a mile - long vectors get big scores.
  Euclid : B wins and the order is ASCENDING - it is a distance, lower = closer.
  => Use the metric your embedding model was trained for (usually cosine)."""
)

title("2. Cosine collections store NORMALISED vectors")
stored = client.retrieve("l1_cosine", ids=[1], with_vectors=True)[0]
print(f"inserted [10.0, 10.0]  ->  stored {[round(x, 4) for x in stored.vector]}")
print("Qdrant normalises once at insert, then cosine is just a cheap dot product.")

title("3. CRUD on points")
name = "l1_crud"
reset_collection(client, name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))

step("upsert = insert or replace (idempotent, so retries are safe)")
client.upsert(name, points=POINTS, wait=True)
client.upsert(name, points=[models.PointStruct(id=1, vector=[0.0, 1.0], payload={"name": "A-v2"})], wait=True)
print("   count after upserting id=1 twice:", client.count(name, exact=True).count)
print("   id=1 payload is now:", client.retrieve(name, ids=[1])[0].payload, "(whole point replaced)")

step("point ids: unsigned int or UUID - nothing else")
try:
    client.upsert(name, points=[models.PointStruct(id="doc-42", vector=[1.0, 0.0])], wait=True)
except Exception as e:
    print("   id='doc-42' rejected:", type(e).__name__)
client.upsert(
    name,
    points=[models.PointStruct(id="5c56c793-69f3-4fbf-87e6-c4bf54c28c26", vector=[1.0, 0.0], payload={"name": "uuid"})],
    wait=True,
)
print("   UUID id accepted")

step("retrieve by id (no search involved)")
for p in client.retrieve(name, ids=[2, 3], with_payload=True, with_vectors=False):
    print("  ", p.id, p.payload)

step("scroll = iterate over everything with a cursor (no ranking)")
page, next_offset = client.scroll(name, limit=2, with_payload=["name"])
print("   page 1:", [(p.id, p.payload["name"]) for p in page], "| next cursor:", next_offset)
page, next_offset = client.scroll(name, limit=2, offset=next_offset, with_payload=["name"])
print("   page 2:", [(p.id, p.payload["name"]) for p in page], "| next cursor:", next_offset)

step("delete")
client.delete(name, points_selector=models.PointIdsList(points=[3]), wait=True)
print("   count after deleting id=3:", client.count(name, exact=True).count)

title("4. What a collection looks like")
info = client.get_collection(name)
print("status        :", info.status.value)
print("points_count  :", info.points_count)
print("vector params :", info.config.params.vectors)
print("hnsw defaults :", info.config.hnsw_config)
print("optimizer     : indexing_threshold =", info.config.optimizer_config.indexing_threshold, "KB")

print(
    """
Try it yourself
  1. Add a point D = [-1, -1]. Predict its score under each metric, then check.
  2. Upsert with wait=False and print the returned status. What changed?
  3. Open http://localhost:6333/dashboard and find these collections."""
)
