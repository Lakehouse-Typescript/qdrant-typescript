# Running the database

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [CLI](../README.md#command-line) · [Features](../FEATURES.md) · [Guide](usage.md)

[Process and storage](#process-and-storage) · [HTTP service](#http-service) · [Backup and restore](#backup-and-restore) · [Limits and deployment scope](#limits-and-deployment-scope)

## Process and storage

`openDatabase()` creates an in-memory database. `openDatabase({ path: './data' })` opens a directory and stores collection definitions, points, aliases and saved snapshots in `qdrant.sqlite`. The server CLI defaults to `./data`. Programmatic `startServer()` defaults to memory.

One process owns the directory at a time. For several clients, start one server and share its REST URL. `close()` releases the directory. An embedded database passed to `startServer({ database })` stays open after the HTTP server closes. A server that opens its own database closes it on shutdown.

Persistent writes use SQLite transactions with full synchronous commits. After an unexpected exit the next open loads committed records and rebuilds payload and sparse indexes. Dense HNSW indexes are built in memory on demand. Both modes keep active points and indexes in RAM. Size collections for the memory available to the Node.js process.

Database calls are synchronous. Batch related point changes together to amortize commit cost. Schedule large imports, graph construction, and snapshot operations during quiet periods. Use a dedicated server process when the application needs a responsive event loop during this work.

## HTTP service

```sh
qdrant-ts serve --host 127.0.0.1 --port 6333 --data ./data
```

| Setting | Environment variable | Default |
| --- | --- | --- |
| Address | `QDRANT__SERVICE__HOST` | `127.0.0.1` |
| Port | `QDRANT__SERVICE__HTTP_PORT` | `6333` |
| Storage directory | `QDRANT__STORAGE__STORAGE_PATH` | `./data` |
| Shared API key | `QDRANT__SERVICE__API_KEY` | Local access |

The server binds to loopback by default. Set the API key in the process environment or use the `apiKey` server option. Clients can send an `api-key` header or a bearer token. The key grants full access. For a shared deployment, use an HTTPS reverse proxy with access controls and network isolation.

`/livez`, `/healthz`, and `/readyz` are public probes. `/metrics` returns request and collection counters. The request body limit defaults to 32 MiB and is configurable with `maxBodyBytes`. Use `wait=true` for a completed response. Writes commit synchronously even when the service returns an acknowledgement.

REST errors carry an HTTP status and `status.error`. Embedded calls throw `QdrantError` with a numeric `status` and, where relevant, a `pointId`.

## Backup and restore

Use the CLI with a closed data directory. Backup creates a new file. Restore into an empty directory by default. Use `--overwrite` to explicitly replace the target.

```sh
qdrant-ts backup library.snapshot --data ./data
qdrant-ts restore library.snapshot --data ./recovered
qdrant-ts backup books.snapshot --data ./data --collection books
qdrant-ts restore books.snapshot --data ./recovered --collection books_copy
```

Use `db.createSnapshot('books')` to save a collection while the database is open. The result includes a name, size, creation time and SHA-256 checksum. Pass that name to `db.readSnapshot(name, 'books')`. For a portable backup, copy the bytes to separate storage. A full database archive includes all collections and aliases. Saved snapshot history lives separately from the data in each archive.

```ts
const archive = db.createSnapshot('books')
const bytes = db.readSnapshot(archive.name, 'books')
db.restoreSnapshot(bytes, { collection: 'books_copy', checksum: archive.checksum })
```

The HTTP collection snapshot routes support creation, listing, download, deletion, multipart upload with field `snapshot`, and binary upload. Recover by a local snapshot name or `snapshot://books/<snapshot-name>`. A recovery request replaces the destination collection after validation. Export and restore use the package's versioned `qdrant-typescript/1` gzip JSON format with a 512 MiB uncompressed limit. For data exchange with a native Qdrant deployment, scroll records with payloads and vectors and upsert them in batches.

## Limits and deployment scope

Enable `strict_mode_config.enabled` on each collection that needs limits. The public `StrictModeConfig` type lists the supported controls.

- Set `max_query_limit`, `search_max_batchsize`, `upsert_max_batchsize`, `max_payload_index_count`, and `max_points_count` to bound requests and collection growth.
- Set `read_rate_limit` and `write_rate_limit` for token buckets that refill each minute. A response with status 429 provides `Retry-After` in seconds. Buckets live in the running collection.
- Use `unindexed_filtering_retrieve`, `unindexed_filtering_update`, and `require_tenant_filter` to guide index use. Tenant filtering checks top-level `must` matches for indexed tenant fields. Direct ID retrieval stays available. Enforce access permissions at the application boundary.
- The vector budget estimates four bytes per dense coordinate and eight bytes per sparse entry. The payload budget uses JSON byte length, rounded up to 4 KiB pages for nonempty payloads with explicit `on_disk_payload: true`. These are admission estimates. Measure actual disk and memory use separately.

This implementation targets the single-node REST data path. The engine handles storage through SQLite and computes rankings in TypeScript. Collection tuning fields for native storage, optimization and quantization can round-trip as configuration metadata. The `timeout` parameter supports validation and strict-mode admission. Plan synchronous execution time at the client and service level. For distributed replication, custom sharding, gRPC, native snapshot exchange, or managed inference, use a native Qdrant service.
