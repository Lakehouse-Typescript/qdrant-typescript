# Qdrant TypeScript — Embedded vector search

Run a vector database inside a Node.js application or start a local REST server for Qdrant clients. The search engine is written in TypeScript. Node.js provides HTTP, compression, and transactional disk storage. The package has zero runtime dependencies.

Node.js 22.18+ · [Quick start](#quick-start) · [Features](FEATURES.md) · [Embedded search](#search-in-your-process) · [REST client](#connect-a-qdrant-client) · [Development](#development) · [License](#license)

- Search dense vectors with cosine, dot product, Euclidean, or Manhattan distance.
- Combine sparse BM25 retrieval and dense search, rerank with multivectors, and group results by a payload field.
- Start with exact search. Opt into HNSW for repeated nearest-neighbor queries.
- Keep collections in memory or open a directory for persistence, backups, and recovery.

## Quick start

From the project directory, run the embedded and hybrid search examples.

```sh
npm ci
npm run build
node examples/embedded.ts
node examples/hybrid.mjs
```

The [embedded search](examples/embedded.ts) returns `Museum` with a cosine score of `0.9938837`. The [hybrid search](examples/hybrid.mjs) ranks the Alps trail guide first.

To use the package in another project, run `npm pack` in this directory and install the resulting archive with `npm install /path/to/qdrant-typescript-0.1.0.tgz`.

## Search in your process

```ts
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
  console.log(points[0].payload?.name) // Museum
} finally {
  db.close()
}
```

The embedded methods run synchronously and return the result directly. Use `openDatabase({ path: './data' })` to reopen stored collections. Use `collectionExists(name).exists` to initialize each collection once.

To explore a wider mix of results, try maximal marginal relevance (MMR) inside the same `try` block. The first result is the nearest point. Each later choice balances similarity to the query with variety across the selected points.

```ts
const places = db.query('places', {
  query: { nearest: [0.9, 0.1], mmr: { diversity: 0.5, candidates_limit: 10 } },
  limit: 2,
  with_payload: ['name'],
})
console.log(places.points.map(point => point.payload?.name)) // ['Museum', 'Park']
```

Use `diversity: 0` for the original relevance order. Raise it toward `1` to favor variety. Set `candidates_limit` to cover the page size plus any offset.

For hybrid search, the [hybrid example](examples/hybrid.mjs) indexes book titles with `qdrant/bm25`, filters by topic, and combines two rankings with reciprocal rank fusion.

## Connect a Qdrant client

Start a persistent server on the loopback interface.

```sh
npm start -- serve --data ./data --port 6333
```

The installed commands are `qdrant-ts` and `qdrant-typescript`. Use `qdrant-ts serve --memory` for an ephemeral database.

In another terminal, query the running service.

```sh
curl http://127.0.0.1:6333/readyz
curl http://127.0.0.1:6333/collections
```

The [official JavaScript client example](examples/client.mjs) starts its own server on a free port, runs a search, and closes it.

```sh
node examples/client.mjs
```

Use the [server example](examples/server.ts) to share an existing database with a client.

```ts
import { openDatabase } from 'qdrant-typescript'
import { startServer } from 'qdrant-typescript/server'

const database = openDatabase()
const service = await startServer({ database, port: 0 })
try {
  console.log(service.url)
  const response = await fetch(service.url + '/collections')
  console.log(await response.json())
} finally {
  await service.close()
  database.close()
}
```

## Guides

[Operations](docs/operations.md) · [Verification](docs/verification.md)

## Development

```sh
npm run typecheck
npm test
npm run format:check
npm run test:package
```

See [verification](docs/verification.md) for the upstream REST suite, side-by-side comparisons, and benchmarks.

## License

[Apache License 2.0](LICENSE). This is an independent implementation targeting the [Qdrant 1.21 REST API](https://api.qdrant.tech/v-1-21-x/api-reference/search/query-points). See [NOTICE](NOTICE) for attribution.
