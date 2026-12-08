"""Lesson 8 - Running Qdrant in production: multitenancy, aliases, snapshots.

These are the 'have you actually operated this?' interview questions.
Needs a real server.

Run:  python 08_production.py
"""

from qdrant_client import models

from common import DENSE_SIZE, QDRANT_URL, build_cards_collection, embed, get_client, load_cards, card_text, show, step, title

client = get_client(require_server=True)

# ---------------------------------------------------------------------------
title("1. Multitenancy: one collection, many tenants")
# ---------------------------------------------------------------------------
TENANTS = "l8_tenants"
if client.collection_exists(TENANTS):
    client.delete_collection(TENANTS)
client.create_collection(
    TENANTS,
    vectors_config=models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE),
    # m=0         -> do not build one global graph across all tenants
    # payload_m=16 -> build a graph per value of each indexed payload field
    # Every query is filtered by tenant, so a global graph would never be used.
    hnsw_config=models.HnswConfigDiff(m=0, payload_m=16),
)
# is_tenant=True tells storage to keep each tenant's points physically together.
client.create_payload_index(
    TENANTS, "tenant_id", models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)
)

cards = load_cards()
vectors = embed([card_text(c) for c in cards])
tenant_names = ["acme", "globex", "initech"]
client.upsert(
    TENANTS,
    points=[
        models.PointStruct(
            id=c["id"],
            vector=v,
            payload={"tenant_id": tenant_names[i % 3], "question": c["question"], "topic": c["topic"]},
        )
        for i, (c, v) in enumerate(zip(cards, vectors))
    ],
    wait=True,
)


def search_for_tenant(tenant: str, text: str, limit: int = 3):
    """The tenant filter is added in ONE place, server-side code, never by the caller."""
    return client.query_points(
        TENANTS,
        query=embed([text])[0],
        query_filter=models.Filter(
            must=[models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant))]
        ),
        limit=limit,
        with_payload=True,
    ).points


for tenant in tenant_names:
    hits = search_for_tenant(tenant, "how does indexing work?")
    step(f"tenant={tenant}  (sees only: {sorted({h.payload['tenant_id'] for h in hits})})")
    show(hits)
print("\nWhy not a collection per tenant? Each collection has its own segments, optimizer")
print("and overhead. Thousands of them exhaust the node long before the data does.")

# ---------------------------------------------------------------------------
title("2. Aliases: zero-downtime reindexing (blue/green)")
# ---------------------------------------------------------------------------
ALIAS = "l8_prod"
build_cards_collection(client, "l8_v1")
client.update_collection_aliases(
    change_aliases_operations=[
        models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name="l8_v1", alias_name=ALIAS))
    ]
)


def alias_target() -> str:
    return next(a.collection_name for a in client.get_aliases().aliases if a.alias_name == ALIAS)


step(f"the application only ever knows the name {ALIAS!r}")
print(f"   {ALIAS} -> {alias_target()}   points: {client.count(ALIAS, exact=True).count}")

step("build v2 in the background (here: same cards, now with a sparse vector too)")
build_cards_collection(client, "l8_v2", hybrid=True)

step("switch in ONE atomic request: delete alias + create alias")
client.update_collection_aliases(
    change_aliases_operations=[
        models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=ALIAS)),
        models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name="l8_v2", alias_name=ALIAS)),
    ]
)
info = client.get_collection(ALIAS)
print(f"   {ALIAS} -> {alias_target()}   sparse vectors: {list(info.config.params.sparse_vectors or {})}")
print("   Rollback is the same call pointing back at l8_v1.")

# ---------------------------------------------------------------------------
title("3. Snapshots: backup and restore")
# ---------------------------------------------------------------------------
snap = client.create_snapshot("l8_v1", wait=True)
print(f"created  : {snap.name}  ({snap.size / 1e6:.0f} MB)")
print("           Large for 50 points: a snapshot copies the collection's files as they")
print("           are on disk, including space the storage pre-allocates. Budget for it.")
print("on server:", [s.name for s in client.list_snapshots("l8_v1")])

step("restore it into a brand new collection")
RESTORED = "l8_restored"
if client.collection_exists(RESTORED):
    client.delete_collection(RESTORED)
try:
    client.recover_snapshot(RESTORED, location=f"{QDRANT_URL}/collections/l8_v1/snapshots/{snap.name}", wait=True)
    print(f"   {RESTORED}: {client.count(RESTORED, exact=True).count} points restored")
except Exception as e:
    print(f"   recover failed: {type(e).__name__}: {str(e)[:200]}")
print("In a cluster a snapshot covers ONE node's shards - you snapshot every node.")
# Clean up so repeated runs do not fill the disk.
client.delete_snapshot("l8_v1", snap.name, wait=True)
client.delete_collection(RESTORED)
print("(snapshot and restored collection deleted again to save disk)")

# ---------------------------------------------------------------------------
title("4. Write guarantees: wait=False vs wait=True")
# ---------------------------------------------------------------------------
point = models.PointStruct(id=9001, vector={"dense": [0.0] * DENSE_SIZE}, payload={"question": "temp"})
print("wait=False ->", client.upsert("l8_v1", points=[point], wait=False).status.value, " (in the WAL, not yet searchable)")
print("wait=True  ->", client.upsert("l8_v1", points=[point], wait=True).status.value, " (applied and visible)")
client.delete("l8_v1", points_selector=models.PointIdsList(points=[9001]), wait=True)

# ---------------------------------------------------------------------------
title("5. What to look at when something is wrong")
# ---------------------------------------------------------------------------
info = client.get_collection("l8_v1")
print("status                :", info.status.value, " (green ok / yellow optimizing / grey pending / red error)")
print("optimizer_status      :", info.optimizer_status)
print("points_count          :", info.points_count)
print("indexed_vectors_count :", info.indexed_vectors_count, " (0 is normal here: 50 points are below indexing_threshold)")
print("segments_count        :", info.segments_count)
print(f"\nmetrics   : curl {QDRANT_URL}/metrics     (Prometheus format)")
print(f"health    : curl {QDRANT_URL}/readyz")
print(f"dashboard : {QDRANT_URL}/dashboard")

print(
    """
Not runnable on one node, but know how to explain it
  shard_number             how many pieces a collection is split into (capacity)
  replication_factor       copies of each shard on different nodes (availability)
  write_consistency_factor replicas that must ack a write before it succeeds
  read consistency         1 | majority | quorum | all, per request
  write ordering           weak | medium | strong, per request
  Raft                     used for cluster metadata only, not for point writes

Try it yourself
  1. Search l8_tenants WITHOUT a tenant filter. It still works - why is that slower
     at scale with m=0? (hint: there is no global graph)
  2. Point the alias back at l8_v1 and confirm the sparse vector is gone.
  3. Start the server with QDRANT__SERVICE__API_KEY=secret and connect with
     QdrantClient(url=..., api_key='secret'). What happens without the key?"""
)
