# Qdrant by Example

Learn the [Qdrant](https://qdrant.tech) vector database by running it. Eight
short lessons and one small app cover what an engineer is expected to know in
an interview: the data model, filtering, hybrid search, HNSW tuning,
quantization, the Query API, and production operations.

- Every script runs on its own, prints what to notice, and ends with exercises.
- Claims are measured, not asserted: the HNSW and quantization lessons compute
  recall against exact search on your machine.
- The dataset is 50 Qdrant interview questions with answers
  ([data/cards.json](data/cards.json)), so every search you run is also revision.
- No Docker required. No API keys. Embeddings run locally.

## Quick start

Requires Python 3.10+ and about 1 GB of free disk.

```sh
git clone https://github.com/shashismg/qdrant_practice.git && cd qdrant_practice
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

./start_server.sh        # terminal 1: downloads Qdrant on first run, then starts it
python 01_basics.py      # terminal 2
```

`start_server.sh` fetches the official Qdrant binary and Web UI for macOS or
Linux into `.qdrant_server/` and serves on `localhost:6333`. With Docker, run
`docker compose up` instead. On Windows, use Docker.

Once it is running, open the dashboard at http://localhost:6333/dashboard to
browse the collections each lesson creates.

The first run of lesson 2 downloads the embedding model
(`all-MiniLM-L6-v2`, about 90 MB); lesson 4 also downloads a small cross-encoder.

## Lessons

| # | Script | What you will be able to explain |
|---|--------|----------------------------------|
| 1 | [01_basics.py](01_basics.py) | Collections, points, payload. Cosine vs dot vs Euclid on 2-D vectors you can check by hand. Upsert, retrieve, scroll, delete. |
| 2 | [02_semantic_search.py](02_semantic_search.py) | The ingest pipeline. Why dense search matches meaning. `score_threshold`, payload selection, batch queries. |
| 3 | [03_filtering.py](03_filtering.py) | `must` / `should` / `must_not`, ranges, full-text match, payload indexes, facets, update and delete by filter. Pre- vs post-filtering. |
| 4 | [04_hybrid_search.py](04_hybrid_search.py) | Sparse vectors and BM25 built by hand, the IDF modifier, `prefetch`, RRF vs DBSF fusion, cross-encoder reranking. |
| 5 | [05_hnsw_tuning.py](05_hnsw_tuning.py) | `m`, `ef_construct`, `hnsw_ef` with measured recall. Indexing threshold, segments, the bulk-load pattern. |
| 6 | [06_quantization.py](06_quantization.py) | Scalar vs binary quantization, rescoring, oversampling, the RAM/disk layout for large collections. |
| 7 | [07_advanced_queries.py](07_advanced_queries.py) | Recommend, discover, grouping, MMR, score-boosting formulas, random sampling. |
| 8 | [08_production.py](08_production.py) | Multitenancy (`is_tenant`, `payload_m`), aliases for zero-downtime reindexing, snapshots, write guarantees, health and metrics. |
| 9 | [flashcards.py](flashcards.py) | Capstone app: hybrid search with filters, and a quiz that uses the recommend query to drill what you miss. |

[common.py](common.py) holds the shared pieces and is worth reading once: the
client setup, the embedding call, and a 20-line BM25 sparse encoder.

Lessons 5, 6 and 8 need the server. The others also run without one, using the
Python client's in-memory mode, which is brute force only.

## What the measurements look like

From a run on an Apple Silicon laptop with Qdrant 1.20.3. Your numbers will
differ slightly; the shape should not.

**HNSW** (lesson 5: 30,000 vectors, 128 dimensions, recall@10 against exact search)

| Setting | Recall@10 |
|---|---|
| `hnsw_ef=10` | 0.893 |
| `hnsw_ef=16` | 0.952 |
| `hnsw_ef=32` | 0.996 |
| `hnsw_ef=64` | 1.000 |
| `m=4, ef_construct=32` at `hnsw_ef=32` | 0.463 |
| `m=48, ef_construct=256` at `hnsw_ef=32` | 0.998 |

**Quantization** (lesson 6: 20,000 vectors, 256 dimensions)

| Setup | Recall@10 |
|---|---|
| No quantization | 1.000 |
| Scalar int8, no rescore | 0.965 |
| Scalar int8, rescore, oversampling 1x | 0.965 |
| Scalar int8, rescore, oversampling 2x | 1.000 |
| Binary, no rescore | 0.345 |
| Binary, rescore, oversampling 4x | 0.786 |
| Binary, rescore, oversampling 16x | 1.000 |

Two things worth noticing: rescoring without oversampling does not change
recall (it re-orders the same candidates), and binary quantization is a poor
fit for low-dimensional vectors.

**Hybrid search** (lesson 4): the query `payload_m` is an exact parameter name.
Dense search ranks the wrong card first; BM25 finds the one card containing the
token; RRF fusion puts it on top.

## The flashcard app

```sh
python flashcards.py ask "why is my filtered search slow?"
python flashcards.py ask "tuning" --topic indexing --max-difficulty 2 -k 5
python flashcards.py quiz --topic filtering -n 5
python flashcards.py topics
```

`ask` is a single Query API call: dense and sparse prefetches, each with a
payload filter, fused with RRF. In `quiz`, a missed card becomes a positive
example for the recommend query, so the next card is a related one.

Add your own cards to `data/cards.json`, then run `python flashcards.py rebuild`.

## Suggested way to study

1. Run a lesson and read its output next to the code.
2. Do the "Try it yourself" exercises at the bottom. Predict the result first.
3. Close the file and explain the topic out loud in two minutes.
4. Run `python flashcards.py quiz --topic <topic>`.

You are done when you can answer these without notes:

- Walk me through what happens when a filtered search request arrives.
- Recall dropped after we added quantization. How do you diagnose and fix it?
- We have 5,000 customers. One collection or 5,000?
- How do you change the embedding model without downtime?
- Dense search misses product codes. What do you change?
- Size a cluster for 100 million 768-dimensional vectors.

## Project layout

```
01_basics.py ... 08_production.py   the lessons, in order
flashcards.py                       capstone CLI
common.py                           client, embeddings, BM25 encoder, helpers
data/cards.json                     50 interview Q&A cards (the dataset)
start_server.sh                     downloads and runs Qdrant locally
docker-compose.yml                  the same, with Docker
```

## Notes

- Set `QDRANT_URL` to point the lessons at a different server, for example a
  Qdrant Cloud cluster. Authentication is not wired in; add `api_key=` in
  `common.get_client` if you need it.
- Each lesson drops and recreates its own collections (prefixed `l1_` to `l8_`),
  so lessons can be re-run in any order.
- The local server has no API key. `start_server.sh` binds it to `127.0.0.1`.
- Not covered, because it needs more than one node: sharding, replication and
  consistency settings. Lesson 8 summarises what to know about them.
- The answers in `data/cards.json` are study notes. Check anything you intend
  to rely on against the [Qdrant documentation](https://qdrant.tech/documentation/).

## License

[MIT](LICENSE)
