"""Lesson 7 - Beyond nearest-neighbour: recommend, discover, group, MMR, boost.

Everything goes through the one Query API (client.query_points); only the
`query` object changes.

Run:  python 07_advanced_queries.py
"""

from qdrant_client import models

from common import build_cards_collection, embed, get_client, show, step, title

COLLECTION = "l7_cards"
client = get_client()
build_cards_collection(client, COLLECTION)
client.create_payload_index(COLLECTION, "topic", models.PayloadSchemaType.KEYWORD)
client.create_payload_index(COLLECTION, "difficulty", models.PayloadSchemaType.INTEGER)


def query(q, limit=4, **kwargs):
    return client.query_points(COLLECTION, query=q, using="dense", limit=limit, **kwargs).points


title("1. Recommend: search by examples instead of by a query vector")
step("positive=[26] - 'more like the quantization overview card'")
show(query(models.RecommendQuery(recommend=models.RecommendInput(positive=[26]))))

step("positive=[26], negative=[30] - '...but less about memory sizing'")
show(query(models.RecommendQuery(recommend=models.RecommendInput(positive=[26], negative=[30]))))

step("positive=[9, 40] with strategy=best_score (HNSW + multitenancy: two unrelated likes)")
show(
    query(
        models.RecommendQuery(
            recommend=models.RecommendInput(positive=[9, 40], strategy=models.RecommendStrategy.BEST_SCORE)
        ),
        limit=5,
    )
)
print("\naverage_vector would blend #9 and #40 into one point between them, which may")
print("be near neither. best_score scores each candidate against each example.")

title("2. Discover: a target, constrained by positive/negative example pairs")
target = embed(["how to make search fast"])[0]
step("target only (plain search)")
show(query(target))
step("same target, context = [like #26 quantization, unlike #21 hybrid search]")
show(
    query(
        models.DiscoverQuery(
            discover=models.DiscoverInput(target=target, context=[models.ContextPair(positive=26, negative=21)])
        )
    )
)
print("\nThe pair splits the space in two. Candidates on the 'quantization' side win first;")
print("closeness to the target only breaks ties. Scores are not similarities here.")

title("3. Grouping: best hits per group (think: one result per document)")
vec = embed(["how do I scale to a very large number of vectors?"])[0]
step("plain top 6 - one topic can dominate")
show(query(vec, limit=6))
step("group_by='topic', 3 groups, up to 2 hits each")
groups = client.query_points_groups(
    COLLECTION, query=vec, using="dense", group_by="topic", limit=3, group_size=2
).groups
for g in groups:
    print(f"  [{g.id}]")
    for h in g.hits:
        print(f"      {h.score:.3f}  #{h.id:<3} {h.payload['question'][:58]}")

title("4. MMR: relevance vs diversity")
vec = embed(["quantization"])[0]
step("plain top 5")
show(query(vec, limit=5))
step("MMR, diversity=0.8")
show(query(models.NearestQuery(nearest=vec, mmr=models.Mmr(diversity=0.8, candidates_limit=30)), limit=5))
print("\nMMR penalises candidates that are similar to results already picked, so the")
print("list covers more ground. Useful when an LLM context window is the bottleneck.")

title("5. Score boosting: mix payload signals into the ranking")
vec = embed(["how does the index work?"])[0]
step("plain top 5 (see the difficulty of each)")
plain = query(vec, limit=5)
show(plain)
print("   difficulty:", [p.payload["difficulty"] for p in plain])

step("formula: $score + 0.25 if difficulty == 1  (prefer beginner cards)")
boosted = client.query_points(
    COLLECTION,
    prefetch=models.Prefetch(query=vec, using="dense", limit=20),
    query=models.FormulaQuery(
        formula=models.SumExpression(
            sum=[
                "$score",
                models.MultExpression(
                    mult=[0.25, models.FieldCondition(key="difficulty", match=models.MatchValue(value=1))]
                ),
            ]
        )
    ),
    limit=5,
).points
show(boosted)
print("   difficulty:", [p.payload["difficulty"] for p in boosted])
print("\nA filter would have REMOVED the harder cards. A formula only re-orders them.")

title("6. Queries with no vector at all")
step("random sample (used by the quiz in flashcards.py)")
show(client.query_points(COLLECTION, query=models.SampleQuery(sample=models.Sample.RANDOM), limit=3).points)
step("order by a payload field")
show(client.query_points(COLLECTION, query=models.OrderByQuery(order_by="difficulty"), limit=3).points)

print(
    """
Try it yourself
  1. Recommend with positive=[21] (hybrid search) and negative=[6]. Explain the result.
  2. Change MMR diversity from 0.0 to 1.0 in steps. When does it stop being useful?
  3. Rewrite the boost as a multiplication instead of an addition. Which is safer
     when scores from different queries have different ranges?"""
)
