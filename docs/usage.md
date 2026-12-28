# Qdrant TypeScript — Search and REST examples

[Project and setup](../README.md)

## Diversify search results

In the [embedded query](../README.md#search-in-your-process), add this inside the `try` block.

Use maximal marginal relevance (MMR) to vary the results. The first result is the nearest point. Each later choice balances similarity to the query with variety across the selected points.

```ts
const places = db.query('places', {
  query: { nearest: [0.9, 0.1], mmr: { diversity: 0.5, candidates_limit: 10 } },
  limit: 2,
  with_payload: ['name'],
})
console.log(places.points.map(point => point.payload?.name)) // ['Museum', 'Park']
```

Use `diversity: 0` for the original relevance order. Raise it toward `1` to favor variety. Set `candidates_limit` to cover the page size plus any offset.

For hybrid search, the [hybrid example](../examples/hybrid.mjs) indexes book titles with `qdrant/bm25`, filters by topic, and combines two rankings with reciprocal rank fusion.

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

The [official JavaScript client example](../examples/client.mjs) starts its own server on a free port, runs a search, and closes it.

```sh
node examples/client.mjs
```

Use the [server example](../examples/server.ts) to share an existing database with a client.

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

[Operations](operations.md) · [Verification](verification.md)

## Development

```sh
npm run typecheck
npm test
npm run format:check
npm run test:package
```

See [verification](verification.md) for the upstream REST suite, side-by-side comparisons, and benchmarks.
