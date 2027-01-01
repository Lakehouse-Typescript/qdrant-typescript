# Verification and performance

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [CLI](../README.md#command-line) · [Features](../FEATURES.md) · [Guide](usage.md)

[Local checks](#local-checks) · [Reference comparisons](#reference-comparisons) · [Upstream REST tests](#upstream-rest-tests) · [Indexing and measurement](#indexing-and-measurement)

## Local checks

Run these commands from the source directory with Node.js 22.18 or newer.

```sh
npm ci
npm run typecheck
npm test
npm run format:check
npm run test:package
```

The local suite covers the embedded API, REST client workflows, exact and approximate retrieval, strict mode, rollbacks, restart after forced termination, snapshots, and CLI backup and restore. The package check installs a freshly packed archive into an isolated project offline, compiles a TypeScript consumer, runs examples, and starts the installed CLI.

## Reference comparisons

Start [Qdrant v1.21.0](https://github.com/qdrant/qdrant/releases/tag/v1.21.0) on a local port. The comparison script creates temporary collections with random names, checks results, then deletes those collections. It starts the TypeScript service on a separate free port.

```sh
QDRANT_URL=http://127.0.0.1:6333 npm run test:reference
```

The seeded comparison checks 328 rankings and score sets using the official JavaScript REST client. It checks exact IDs and order plus a floating-point tolerance of `0.00002 × max(1, abs(reference score))`. The workload covers all four distances, point references, offsets, filters, BM25 documents, hybrid fusion, recommendations and feedback.

## Upstream REST tests

Use a [Qdrant v1.21.0 source checkout](https://github.com/qdrant/qdrant/tree/v1.21.0/tests/openapi) and a Python environment with its test dependencies. Set `PYTHON` to the environment's Python executable. `OPENAPI_FILE` defaults to the checkout's `docs/redoc/master/openapi.json`.

```sh
QDRANT_SOURCE=/path/to/qdrant PYTHON=/path/to/venv/bin/python npm run test:upstream
```

The upstream runner lists the selected modules and individual tests explicitly and points them at a disposable, in-memory TypeScript server. The v1.21.0 selection exercises 899 cases, including vector dimension limits, full snapshots and the Python client's case-sensitive stopword test over REST. This count measures the selected REST behaviors. The reference and upstream commands are optional local checks.

## Indexing and measurement

### Ordered pages

After `npm run build`, run `node scripts/benchmark-order.mjs` to measure the first ordered scroll and 50 warm reads over 100,000 distinct nanosecond timestamps. Each page checks 20 point IDs and their exact order values. The workload alternates between ascending and descending reads with different inclusive starting values.

Integer and float indexes cache sorted keys on the first ordered read. The cache uses space proportional to the number of distinct values. Adding or removing a key invalidates the cache. Reads use current point IDs for each key and break ties by ascending ID in either direction. Prefetch results and small indexed subsets are sorted directly. Integer ordering skips fractional payloads and unsafe JavaScript numbers. Use `bigint` outside the safe integer range.

### Vector search

Use `npm run benchmark` for the default 10,000-point workload with 128-dimensional vectors. Set `HNSW=1` to include approximate queries and compare the top ten IDs to exact results. Set `POINTS`, `DIMENSIONS`, or `HNSW_EF` to change the workload.

```sh
HNSW=1 HNSW_EF=96,256,384 npm run benchmark
```

Exact search is the default. For a dense single-vector field, use `params: { hnsw_ef: 256 }` to request graph traversal. Increase the beam width for higher recall. Set `params: { exact: true }` to force a scan. For dense queries with a payload filter, add `params: { hnsw_ef: 256, filtered_hnsw: true }` to let HNSW traverse the full graph and retain matching neighbors. This package option works through the embedded API and its REST server. Small indexed subsets and searches that exhaust the traversal budget use exact evaluation. Both paths check current payloads and rescore the latest vectors. Prefetch reranking, small collections and multivector scoring use exact evaluation. Sparse queries use dimension postings.

```ts
db.buildVectorIndex('library', 'meaning')
const result = db.query('library', {
  using: 'meaning',
  query: [1, 0.1, 0],
  params: { hnsw_ef: 256 },
  limit: 10,
})
```

Use `buildVectorIndex(collectionName)` for the default unnamed vector. The first eligible approximate query builds the graph if needed. Search scores new and changed vectors alongside graph candidates, using the latest values. Deleted vectors leave the results immediately. Payload-only updates preserve the graph. The reported `indexed_vectors_count` counts current vectors represented in the graph. A collection configuration or schema change rebuilds the in-memory collection. Warm the index after bulk loads or restart to move that cost out of request latency.

Once changes affect at least 10% of a graph (minimum 64 vectors), eligible searches build a replacement in small batches. The previous graph and pending changes serve queries until the replacement is ready. Allow memory for both graphs during this refresh. Call `buildVectorIndex` to complete a fresh build immediately. Set `MIXED=1` with `HNSW=1` to measure latency and recall after individual writes at the first beam width.

One local Node.js 24 run measured a 4.95 second graph build. Across 100 measured queries, median exact latency was 4.78 ms. At `hnsw_ef=96` the median was 0.79 ms with 75.8% recall@10. At `hnsw_ef=384` it was 2.57 ms with 98.4% recall@10. These figures describe the seeded random workload on one machine. Measure representative vectors and filters when choosing a beam width.
