# Qdrant TypeScript

Search a vector collection inside your Node.js app or make it available to Qdrant clients over HTTP. Combine keyword and vector rankings with metadata filters. This independent implementation supports exact search and HNSW indexing.

Node.js 22.18+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [CLI](#command-line) · [Features](https://github.com/Lakehouse-Typescript/qdrant-typescript/blob/main/FEATURES.md) · [Search and REST examples](docs/usage.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

From the repository root, compare [embedded search](examples/embedded.ts) with [hybrid search](examples/hybrid.mjs).

```sh
npm ci
npm run build
node examples/embedded.ts
node examples/hybrid.mjs
```

- A search for places in Berlin returns `Museum` with a cosine score of `0.9938837`.
- A search for travel books combines BM25 and dense vector rankings. `Trail guide to the Alps` comes first.

## Search in your process

Save this as `places.mjs` in the repository root and run `node places.mjs`. The filter keeps only Berlin locations. The query asks for the nearest match and prints its name, `Museum`.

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

To keep your collections on disk, use `openDatabase({ path: "./data" })`. To use this build in another project, create an archive with `npm pack`.

[Connect a Qdrant client](docs/usage.md#connect-a-qdrant-client) · [Operations](docs/operations.md) · [Verification](docs/verification.md)

The compatibility target is the [Qdrant 1.21 REST API](https://api.qdrant.tech/v-1-21-x/api-reference/search/query-points).

## Command line

After `npm run build`, use `node dist/cli.js --help` for options or `node dist/cli.js --version` to check the version. The installed command is `qdrant-ts`.

Run `node dist/cli.js serve --memory --port 6333` for a temporary local collection. The [traced search example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/traced-search.md) checks the nearest result and follows the time spent on the request.

## Install from source

From the repository root, install this checkout in a temporary project. The last command prints the version of the installed `qdrant-ts` CLI.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/qdrant-ts" --version
```
