# Feature guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI](README.md#command-line) · [Guide](docs/usage.md)

[Collections and writes](#collections-and-writes) · [Read paths](#read-paths) · [Search](#search) · [Payloads](#payloads) · [REST compatibility](#rest-compatibility)

The package targets single-node applications with a working set that fits in memory. The embedded API and HTTP service use the same engine. Persistent mode stores data through Node.js SQLite transactions.

## Collections and writes

| Task | Embedded methods |
| --- | --- |
| Manage collections | `createCollection`, `getCollections`, `getCollection`, `collectionExists`, `getOptimizations`, `updateCollection`, `deleteCollection` |
| Switch an alias atomically | `updateCollectionAliases`, `getAliases`, `getCollectionAliases` |
| Manage vector names | `createVectorName`, `deleteVectorName` |
| Write or remove points | `upsert`, `delete`, `batchUpdate` |
| Change selected vectors | `updateVectors`, `deleteVectors` |
| Edit payload fields | `setPayload`, `overwritePayload`, `deletePayload`, `clearPayload` |
| Index payload fields | `createPayloadIndex`, `deletePayloadIndex` |
| Build a dense vector index | `buildVectorIndex` |

A point accepts an unsigned 64-bit integer or a UUID. Use `bigint` for IDs above `Number.MAX_SAFE_INTEGER`. HTTP sends integer IDs as JSON numbers. Choose a client that preserves large integers for that range.

Upsert accepts point lists and column batches. Choose `upsert`, `insert_only`, or `update_only` with `update_mode`. Use `update_filter` for conditional writes. A point upsert replaces the record. A vector update preserves the other vectors and the payload. A batch stages operations in order and commits them together.

### Use packed embeddings

The embedded API reads a LiteLLM `embeddingMatrix` directly as a batch column. A LangChain `Float32Array[]` works in the same position. For named vectors, use a separate column for each name. Elements in the packed matrix follow row-major order, and the view can start at any float offset.

```ts
import { openDatabase } from 'qdrant-typescript'

const db = openDatabase()
db.createCollection('docs', { vectors: { size: 2, distance: 'Cosine' } })
const ids = [9007199254740993n, 9007199254740995n]
const vectors = { data: Float32Array.of(3, 4, 0, 1), rows: 2, dimensions: 2 }
const payloads = ids.map((id, index) => ({ source: id.toString(), index }))
db.upsert('docs', { batch: { ids, vectors, payloads } })

const query = vectors.data.subarray(0, 2)
const { points } = db.query('docs', { query, with_payload: true, limit: 1 })
console.log(points[0]?.id, points[0]?.payload?.index) // 9007199254740993n, 0
db.close()
```

Each row lines up with its ID and payload at the same index. The database owns the stored vector values, so callers can refill the original buffer as soon as `upsert` returns. Use ordinary JSON arrays with the REST API.

## Read paths

| Method | Result |
| --- | --- |
| `getPoint`, `retrieve` | One record or a list in requested ID order |
| `scroll` | Records plus an inclusive `next_page_offset` for ID ordering |
| `count`, `facet` | Matching point count or per-value counts |
| `query`, `queryBatch` | Scored points for one query or a batch |
| `queryGroups` | Groups with ranked hits and optional cross-collection lookup |
| `searchMatrixPairs`, `searchMatrixOffsets` | Sampled nearest-neighbor relationships |
| `search`, `recommend` | Convenience methods returning scored point arrays |

Use `with_payload` for whole payloads, field lists, or include and exclude projections. Use `with_vector` for all vectors or a list of vector names. Scroll returns payloads by default. Ranked queries return scores and IDs by default.

## Search

- Dense vectors support float32, float16 and uint8 storage precision. Cosine normalizes float vectors. The byte cosine scorer keeps the original bytes.
- Sparse vectors use sorted dimensions and inverted postings. The `idf` modifier supports global statistics and a filtered corpus through `params.idf.corpus`.
- The `code` text tokenizer splits identifiers into words and adds joined identifiers for ranking. The built-in `qdrant/bm25` model converts English text to sparse vectors. A text payload index with `scoring: true` also supports `query: { text: 'words' }` with the payload field in `using`.
- Multivectors use `multivector_config: { comparator: 'max_sim' }`. Each query row contributes its best match.
- Nearest-neighbor queries accept vectors or point IDs, optional cross-collection `lookup_from`, score thresholds, offsets, and maximum marginal relevance.
- Recommendations support average-vector, best-score, and sum-of-scores strategies. Discovery, context pairs, and naive relevance feedback are available through `query`.
- Nested `prefetch` stages support reranking, weighted RRF and DBSF, score provenance, and formula scoring over payload values, conditions, arithmetic, dates, geographic distances and decay functions.
- Exact scans use a bounded heap. Dense queries with `params.hnsw_ef` can use HNSW. See [indexing and measurement](docs/verification.md).

## Payloads

Filters support `must`, `must_not`, `should`, `min_should`, nested object arrays, point IDs, vector presence, slices, missing and null values, numeric and datetime ranges, value counts, text, prefix, substring, radius, bounding box and polygon conditions.

Use `bigint` for exact integer payloads and filters outside JavaScript's safe integer range. For example, `{ key: 'at_ns', range: { gt: 1798550000000000000n } }` selects later timestamps. Equality, `any`, `except` and ranges keep adjacent values distinct. A quoted decimal ID stays a string.

An `integer` index supports exact values from −2⁶³ through 2⁶⁴ − 1. Equality filters can use the index across this range. Facet values, group IDs and `order_value` use `number` for safe integers and `bigint` for larger magnitudes. Use `order_by: { key: 'at_ns', start_from: 1798550000000000001n }` to start an ordered page at that timestamp, inclusively. REST responses use unquoted JSON numbers, so choose a client that preserves large integers.

For arrays of objects, use `offers[].price` to match any price. Use a nested condition on `offers` to keep several conditions on the same offer. Use an integer, float or datetime range index for `order_by`. Use a keyword, integer, UUID or boolean index for facets.

## REST compatibility

The service implements collection and alias management, named vectors, payload indexes, point operations, universal query endpoints, matrix and facet endpoints, health probes, basic metrics, and local snapshots. It also handles legacy search, recommendation, and discovery routes.

The root endpoint reports the reference API version and revision used for client compatibility. The HTTP `Server` header and the CLI version identify this package. The service runs with a single local shard. Use the [operations guide](docs/operations.md) for storage, snapshot format, strict-mode limits, and the deployment boundary.
