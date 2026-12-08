"""Lesson 5 - HNSW: measure the recall / latency / build-time trade-off yourself.

Uses synthetic clustered vectors because 50 cards are far too few for an ANN
index to matter. Needs a real server (local mode is always brute force).

Run:  python 05_hnsw_tuning.py        (takes a minute or two)
"""

import time

from qdrant_client import models

from common import clustered_vectors, fmt_ms, get_client, recall_at_k, reset_collection, step, title, wait_until_indexed

N, DIM, N_QUERIES, K = 30_000, 128, 200, 10

client = get_client(require_server=True)
data = clustered_vectors(N + N_QUERIES, DIM)
base, queries = data[:N], data[N:]


def run(name: str, params: models.SearchParams) -> tuple[list[list[int]], float]:
    """Run every query; return the result ids and the mean latency."""
    ids, elapsed = [], 0.0
    for q in queries:
        t = time.perf_counter()
        res = client.query_points(name, query=q.tolist(), limit=K, search_params=params, with_payload=False)
        elapsed += time.perf_counter() - t
        ids.append([p.id for p in res.points])
    return ids, elapsed / len(queries)


def build(name: str, m: int, ef_construct: int) -> None:
    """Bulk-load pattern: upload with indexing off, then switch it on once."""
    reset_collection(
        client,
        name,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=m, ef_construct=ef_construct),
        optimizers_config=models.OptimizersConfigDiff(
            default_segment_number=1,  # one big segment instead of one per CPU core
            indexing_threshold=0,  # 0 = never build HNSW (for now)
        ),
    )
    client.upload_collection(name, vectors=base, ids=range(N), batch_size=1000, wait=True)


title(f"1. Before indexing: {N:,} vectors, no HNSW graph yet")
MAIN = "l5_m16"
build(MAIN, m=16, ef_construct=100)
info = client.get_collection(MAIN)
print(f"points={info.points_count}  indexed_vectors={info.indexed_vectors_count}  segments={info.segments_count}")
truth, brute_latency = run(MAIN, models.SearchParams(exact=True))
print(f"full scan latency: {fmt_ms(brute_latency)} per query  (this is the ground truth, recall = 1.0)")
print("Small collections are served like this on purpose: below indexing_threshold a")
print("scan is fast enough, and building a graph would be wasted work.")

title("2. Switch indexing on and let the optimizer build the graph")
t = time.time()
client.update_collection(MAIN, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1000))
wait_until_indexed(client, MAIN, min_indexed=int(N * 0.8))
info = client.get_collection(MAIN)
print(f"built in {time.time() - t:.1f}s -> status={info.status.value}  indexed_vectors={info.indexed_vectors_count}  segments={info.segments_count}")

title("3. hnsw_ef: the query-time knob (m=16, ef_construct=100)")
print(f"{'hnsw_ef':>8} {'recall@10':>10} {'latency':>11}")
for ef in (10, 16, 32, 64, 128, 256):
    got, latency = run(MAIN, models.SearchParams(hnsw_ef=ef))
    print(f"{ef:>8} {recall_at_k(truth, got):>10.3f} {fmt_ms(latency):>11}")
got, latency = run(MAIN, models.SearchParams(exact=True))
print(f"{'exact':>8} {recall_at_k(truth, got):>10.3f} {fmt_ms(latency):>11}")
print("\nRecall climbs with hnsw_ef and then flattens. You pick the smallest value that")
print("meets your recall target - no rebuild needed. At 30k vectors latency hardly moves")
print("because HTTP overhead dominates; the cost of a large hnsw_ef (and the gap to a")
print("full scan) only shows on bigger collections. Exercise 1 makes that visible.")

title("4. m and ef_construct: the build-time knobs (all searched with hnsw_ef=32)")
print(f"{'m':>4} {'ef_construct':>13} {'build':>8} {'recall@10':>10} {'latency':>11}")
for m, ef_construct in ((4, 32), (16, 100), (48, 256)):
    name = f"l5_m{m}"
    if name != MAIN:
        build(name, m, ef_construct)
        t = time.time()
        client.update_collection(name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1000))
        wait_until_indexed(client, name, min_indexed=int(N * 0.8))
        build_s = f"{time.time() - t:.1f}s"
    else:
        build_s = "above"
    got, latency = run(name, models.SearchParams(hnsw_ef=32))
    print(f"{m:>4} {ef_construct:>13} {build_s:>8} {recall_at_k(truth, got):>10.3f} {fmt_ms(latency):>11}")
print("\nMore edges (m) and a wider build beam (ef_construct) give a better graph, so the")
print("same hnsw_ef finds more true neighbours - paid for in build time and memory.")

step("m=0 switches HNSW off entirely (used for rerank-only vectors and multitenancy)")

print(
    """
Interview angle
  'How would you tune Qdrant for recall?'  ->  measure recall@k against exact=True
  on real queries, raise hnsw_ef until the target is met, and only then consider
  rebuilding with higher m / ef_construct. Never tune blind.

Try it yourself
  1. Raise N to 200_000. How do full-scan latency and HNSW latency each scale?
  2. Remove default_segment_number=1. How many segments do you get, and is HNSW
     built in each? (hint: indexing_threshold is per segment, in KB)
  3. Set spread=2.0 in clustered_vectors (less cluster structure). What happens to recall?"""
)
