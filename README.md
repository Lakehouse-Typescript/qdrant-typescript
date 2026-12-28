# Qdrant TypeScript — Embedded vector database and REST server

Search dense and sparse vectors in Node.js. Combine BM25 and cosine similarity for hybrid search, filter by payload, or serve a collection to Qdrant clients over HTTP. This independent implementation supports exact search and HNSW indexing.

Node.js 22.18+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/qdrant-typescript/blob/main/FEATURES.md) · [Search and REST examples](docs/usage.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

From the checkout, run the [embedded](examples/embedded.ts) and [hybrid](examples/hybrid.mjs) examples.

```sh
npm ci
npm run build
node examples/embedded.ts
node examples/hybrid.mjs
```

The first example returns `Museum` with a cosine score of `0.9938837`. The second combines BM25 and dense vector rankings to put the Alps trail guide first.

## Search in your process

Save this as `places.mjs` in the built checkout and run `node places.mjs`. The query returns the closest point in Berlin.

```js
import { openDatabase } from 'qdrant-typescript'

const db = openDatabase()
try {
  db.createCollection('places', { vectors: { size: 2, distance: 'Cosine' } })
  db.upsert('places', {
    points: [
      { id: 1, vector: [1, 0], payload: { name: 'Museum', city: 'Berlin' } },
      { id: 2, vector: [0, 1], payload: { name: 'Park', city: 'Paris' } },
    ],
  })

  const { points } = db.query('places', {
    query: [0.9, 0.1],
    filter: { must: { key: 'city', match: { value: 'Berlin' } } },
    with_payload: ['name'],
    limit: 1,
  })
  console.log(points[0]?.payload?.name) // Museum
} finally {
  db.close()
}
```

Use `openDatabase({ path: "./data" })` to keep collections on disk. Run `npm pack` to build an archive for another project.

[Connect a Qdrant client](docs/usage.md#connect-a-qdrant-client) · [Operations](docs/operations.md) · [Verification](docs/verification.md)

See the [Qdrant 1.21 REST API](https://api.qdrant.tech/v-1-21-x/api-reference/search/query-points) for the compatibility target.
