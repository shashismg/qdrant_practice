"""Lesson 6 - Quantization: trade precision for memory, then win it back.

Three collections with identical data: no quantization, scalar (int8), binary
(1 bit per dimension). Recall is measured against exact search. Needs a server.

Run:  python 06_quantization.py       (takes a minute or two)
"""

import time

from qdrant_client import models

from common import clustered_vectors, fmt_ms, get_client, recall_at_k, reset_collection, title, wait_until_indexed

N, DIM, N_QUERIES, K = 20_000, 256, 200, 10

client = get_client(require_server=True)
data = clustered_vectors(N + N_QUERIES, DIM, seed=1)
base, queries = data[:N], data[N:]

CONFIGS = {
    "l6_none": None,
    "l6_scalar": models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8,
            quantile=0.99,  # clip the 1% most extreme values so the int8 range is used well
            always_ram=True,  # quantized copy lives in RAM ...
        )
    ),
    "l6_binary": models.BinaryQuantization(binary=models.BinaryQuantizationConfig(always_ram=True)),
}

title("1. Build three collections with the same vectors")
for name, quantization in CONFIGS.items():
    reset_collection(
        client,
        name,
        # ... while the original float32 vectors go to disk (mmap). This is the
        # standard production layout for large collections.
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE, on_disk=True),
        quantization_config=quantization,
        optimizers_config=models.OptimizersConfigDiff(default_segment_number=1, indexing_threshold=1000),
    )
    client.upload_collection(name, vectors=base, ids=range(N), batch_size=1000, wait=True)
    waited = wait_until_indexed(client, name, min_indexed=int(N * 0.8))
    print(f"   {name:<10} ready ({waited:.1f}s)")

raw_mb = N * DIM * 4 / 1e6
print(f"\nvector memory for {N:,} x {DIM}-d:")
print(f"   float32 : {raw_mb:6.1f} MB")
print(f"   int8    : {raw_mb / 4:6.1f} MB  (4x smaller)")
print(f"   binary  : {raw_mb / 32:6.1f} MB  (32x smaller)")
print("Scale that to 100M x 768-d: 307 GB vs 77 GB vs 9.6 GB of RAM.")


def run(name: str, quantization: models.QuantizationSearchParams | None, exact: bool = False):
    params = models.SearchParams(hnsw_ef=128, exact=exact, quantization=quantization)
    ids, elapsed = [], 0.0
    for q in queries:
        t = time.perf_counter()
        res = client.query_points(name, query=q.tolist(), limit=K, search_params=params, with_payload=False)
        elapsed += time.perf_counter() - t
        ids.append([p.id for p in res.points])
    return ids, elapsed / len(queries)


truth, _ = run("l6_none", None, exact=True)
Q = models.QuantizationSearchParams

title("2. Recall@10 against exact search (hnsw_ef=128 everywhere)")
EXPERIMENTS = [
    ("no quantization", "l6_none", None),
    ("scalar, no rescore", "l6_scalar", Q(rescore=False)),
    ("scalar, rescore, oversampling 1x", "l6_scalar", Q(rescore=True, oversampling=1.0)),
    ("scalar, rescore, oversampling 2x", "l6_scalar", Q(rescore=True, oversampling=2.0)),
    ("binary, no rescore", "l6_binary", Q(rescore=False)),
    ("binary, rescore, oversampling 1x", "l6_binary", Q(rescore=True, oversampling=1.0)),
    ("binary, rescore, oversampling 4x", "l6_binary", Q(rescore=True, oversampling=4.0)),
    ("binary, rescore, oversampling 16x", "l6_binary", Q(rescore=True, oversampling=16.0)),
    ("binary collection, quantization ignored", "l6_binary", Q(ignore=True)),
]
print(f"{'setup':<42} {'recall@10':>10} {'latency':>11}")
for label, name, q in EXPERIMENTS:
    got, latency = run(name, q)
    print(f"{label:<42} {recall_at_k(truth, got):>10.3f} {fmt_ms(latency):>11}")

print(
    """
What to notice
  * Scalar loses only a few percent: int8 mostly keeps the neighbour ordering.
  * Rescoring at oversampling 1x changes NOTHING in recall@10: it re-orders the
    same 10 candidates. Rescoring only helps when oversampling gives it extra
    candidates to choose from. The two settings belong together.
  * Binary without rescoring is poor here: 1 bit x 256 dims is too little signal.
    Binary is meant for 1024+ dimensional models - that is the interview answer.
  * Oversampling fetches limit x factor candidates with the cheap vectors, then
    rescoring picks the true top k from them. Recall recovers step by step.
  * Latency on a 20k collection that fits in RAM will NOT show the speed-up.
    Quantization pays off when the originals do not fit in memory.

Try it yourself
  1. Set DIM = 1024 and re-run. How does binary change?
  2. Add models.ProductQuantization(product=models.ProductQuantizationConfig(
     compression=models.CompressionRatio.X16, always_ram=True)) as a fourth setup.
  3. Change quantile to 1.0 for scalar. Does recall move?"""
)
