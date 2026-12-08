"""Lesson 3 - Payload filtering and payload indexes.

Filtering is where vector databases differ most, and it is the most common
interview deep-dive. A filter decides which points are ELIGIBLE; it never
changes the similarity score.

Run:  python 03_filtering.py
"""

from qdrant_client import models
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchText, MatchValue, Range

from common import build_cards_collection, embed, get_client, show, step, title

COLLECTION = "l3_cards"
client = get_client()
build_cards_collection(client, COLLECTION)

title("1. Payload indexes - create them for every field you filter on")
# Without an index Qdrant must read payloads point by point and cannot estimate
# how selective a filter is. With one, the planner can pick a strategy and
# HNSW gets extra per-value edges. Create them BEFORE bulk loading in real life.
client.create_payload_index(COLLECTION, "topic", models.PayloadSchemaType.KEYWORD)
client.create_payload_index(COLLECTION, "tags", models.PayloadSchemaType.KEYWORD)
client.create_payload_index(COLLECTION, "difficulty", models.PayloadSchemaType.INTEGER)
client.create_payload_index(
    COLLECTION,
    "answer",
    models.TextIndexParams(type="text", tokenizer=models.TokenizerType.WORD, lowercase=True),
)
schema = client.get_collection(COLLECTION).payload_schema
for field, s in schema.items():
    print(f"   {field:<11} {s.data_type.value:<8} indexed points: {s.points}")
if not schema:
    print("   (local mode keeps no real indexes - run against the server to see them)")

query = embed(["how do I reduce memory usage?"])[0]


def search(flt: Filter | None, limit: int = 4):
    return client.query_points(COLLECTION, query=query, using="dense", query_filter=flt, limit=limit).points


title("2. Same query, different filters")
step("no filter")
show(search(None))

step("must (AND): topic == 'quantization'")
show(search(Filter(must=[FieldCondition(key="topic", match=MatchValue(value="quantization"))])))

step("must + range: topic == 'indexing' AND difficulty <= 2")
show(
    search(
        Filter(
            must=[
                FieldCondition(key="topic", match=MatchValue(value="indexing")),
                FieldCondition(key="difficulty", range=Range(lte=2)),
            ]
        )
    )
)

step("should (OR) via MatchAny: topic IN ('filtering', 'hybrid')")
show(search(Filter(must=[FieldCondition(key="topic", match=MatchAny(any=["filtering", "hybrid"]))])))

step("must_not (NOT): exclude anything tagged 'quantization' or 'system-design'")
show(search(Filter(must_not=[FieldCondition(key="tags", match=MatchAny(any=["quantization", "system-design"]))])))
print("\n'tags' is an array. A match on an array field means 'any element matches'.")

step("nested boolean: (topic == indexing OR topic == quantization) AND NOT difficulty == 3")
show(
    search(
        Filter(
            must=[
                Filter(
                    should=[
                        FieldCondition(key="topic", match=MatchValue(value="indexing")),
                        FieldCondition(key="topic", match=MatchValue(value="quantization")),
                    ]
                )
            ],
            must_not=[FieldCondition(key="difficulty", match=MatchValue(value=3))],
        )
    )
)

step("full-text match on a text-indexed field: answer contains the word 'vacuum'")
show(search(Filter(must=[FieldCondition(key="answer", match=MatchText(text="vacuum"))])))
print("\nThis is a filter (yes/no), not BM25 ranking. Ranking by keywords is lesson 4.")

title("3. Filters work without any vector: count, scroll, facet")
hard = Filter(must=[FieldCondition(key="difficulty", match=MatchValue(value=3))])
print("count(difficulty == 3):", client.count(COLLECTION, count_filter=hard, exact=True).count)

step("facet = GROUP BY topic, COUNT(*)   (needs a keyword index)")
for hit in client.facet(COLLECTION, key="topic", limit=20).hits:
    print(f"   {hit.value:<13} {hit.count}")

step("scroll ordered by a payload field (needs a range-capable index)")
page, _ = client.scroll(
    COLLECTION,
    scroll_filter=Filter(must=[FieldCondition(key="topic", match=MatchValue(value="queries"))]),
    order_by=models.OrderBy(key="difficulty", direction=models.Direction.DESC),
    limit=4,
    with_payload=["difficulty", "question"],
)
for p in page:
    print(f"   difficulty={p.payload['difficulty']}  #{p.id} {p.payload['question'][:55]}")

title("4. Updating payload and deleting by filter")
step("set_payload MERGES keys; overwrite_payload REPLACES the whole payload")
client.set_payload(COLLECTION, payload={"reviewed": True}, points=[1], wait=True)
print("   after set_payload      :", sorted(client.retrieve(COLLECTION, ids=[1])[0].payload))
client.overwrite_payload(COLLECTION, payload={"reviewed": True}, points=[2], wait=True)
print("   after overwrite_payload:", sorted(client.retrieve(COLLECTION, ids=[2])[0].payload))

step("set_payload by filter: flag every difficulty-3 card")
client.set_payload(COLLECTION, payload={"needs_practice": True}, points=hard, wait=True)
flagged = Filter(must=[FieldCondition(key="needs_practice", match=MatchValue(value=True))])
print("   flagged:", client.count(COLLECTION, count_filter=flagged, exact=True).count)

step("delete by filter: remove a whole topic (how you delete all chunks of a document)")
before = client.count(COLLECTION, exact=True).count
client.delete(
    COLLECTION,
    points_selector=models.FilterSelector(
        filter=Filter(must=[FieldCondition(key="topic", match=MatchValue(value="rag-design"))])
    ),
    wait=True,
)
print(f"   points: {before} -> {client.count(COLLECTION, exact=True).count}")

print(
    """
Interview angle
  Post-filter  = search, then drop non-matching hits   -> may return < k results
  Pre-filter   = find matching ids, then scan them     -> slow when many match
  Qdrant       = check the filter WHILE walking HNSW, and let the planner fall
                 back to a payload-index scan when very few points match.

Try it yourself
  1. Write a filter for: difficulty >= 2 AND tagged 'hnsw' AND topic != 'filtering'.
  2. Use min_should to require at least 2 of 3 tags.
  3. Delete the 'topic' index (client.delete_payload_index) and call facet. Read the error."""
)
