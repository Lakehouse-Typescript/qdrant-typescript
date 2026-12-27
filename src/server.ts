import { timingSafeEqual } from 'node:crypto'
import { createServer as httpServer, type IncomingMessage } from 'node:http'
import { once } from 'node:events'
import { check, integer, object, parse, pathId, QdrantError, serialize, string, validate } from './core.js'
import { openDatabase, type DatabaseOptions, type QdrantDatabase } from './database.js'
import { RateLimitError } from './limits.js'
import { searchRequest } from './query.js'
import type {
  ContextPair,
  GroupRequest,
  Payload,
  QueryRequest,
  Recommendation,
  SearchRequest,
  VectorInput,
} from './types.js'

export interface ServerOptions extends DatabaseOptions {
  database?: QdrantDatabase
  host?: string
  port?: number
  apiKey?: string
  maxBodyBytes?: number
  onError?: (reason: unknown) => void
}
// The root endpoint describes the wire API target. The Server header identifies the implementation.
export const apiVersion = '1.21.0'
export const apiRevision = '59dc45d1027ff33546093a6448b28a53d719544b'

async function body(req: IncomingMessage, max: number) {
  const chunks: Buffer[] = []
  let size = 0
  for await (const chunk of req) {
    size += chunk.length
    if (size > max) throw new QdrantError(413, 'Request body too large')
    chunks.push(chunk)
  }
  return Buffer.concat(chunks, size)
}
function json(bytes: Buffer): Payload {
  if (!bytes.length) return {}
  let value: unknown
  try {
    value = parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes))
  } catch {
    throw new QdrantError(400, 'Format error in JSON body')
  }
  check(object(value), 'Expected a JSON object')
  check(value.shard_key == null, 'Custom shard keys require a sharded collection')
  return value
}
function legacy(mode: string, b: Payload): QueryRequest {
  if (mode === 'search') return searchRequest(b as unknown as SearchRequest)
  if (mode === 'recommend') return { ...b, query: { recommend: b as Recommendation } }
  const { target, context } = b as { target?: VectorInput; context?: ContextPair[] }
  return {
    ...b,
    query: target == null ? { context: context ?? [] } : { discover: { target, context: context ?? [] } },
  }
}
function pointRoute(db: QdrantDatabase, key: string, route: string, method: string, data: Payload) {
  // Every handler validates its input in the shared database and query layers.
  const request = <T>() => data as T
  switch (method + ' ' + route) {
    case 'PUT ':
      return db.upsert(key, request())
    case 'POST ':
      return db.retrieve(key, { with_payload: false, ...request<Parameters<typeof db.retrieve>[1]>() })
    case 'POST delete':
      return db.delete(key, request())
    case 'POST payload':
      return db.setPayload(key, request())
    case 'PUT payload':
      return db.overwritePayload(key, request())
    case 'POST payload/delete':
      return db.deletePayload(key, request())
    case 'POST payload/clear':
      return db.clearPayload(key, request())
    case 'PUT vectors':
      return db.updateVectors(key, request())
    case 'POST vectors/delete':
      return db.deleteVectors(key, request())
    case 'POST batch':
      return db.batchUpdate(key, request())
    case 'POST count':
      return db.count(key, request())
    case 'POST scroll':
      return db.scroll(key, request())
    case 'POST query':
      return db.query(key, request())
    case 'POST query/batch':
      return db.queryBatch(key, request())
    case 'POST query/groups':
      return db.queryGroups(key, request())
    case 'POST search/matrix/offsets':
      return db.searchMatrixOffsets(key, request())
    case 'POST search/matrix/pairs':
      return db.searchMatrixPairs(key, request())
  }
  if (method === 'GET' && route && !route.includes('/')) return db.getPoint(key, pathId(route))
  if (method === 'POST' && /^(search|recommend|discover)(\/(groups|batch))?$/.test(route)) {
    const [mode, format] = route.split('/')
    if (format === 'batch') {
      check(Array.isArray(data.searches), 'Expected searches')
      return data.searches.map((s) => db.query(key, legacy(mode, s)).points)
    }
    const req = legacy(mode, data)
    return format === 'groups' ? db.queryGroups(key, req as GroupRequest) : db.query(key, req).points
  }
  throw new QdrantError(404, 'Unknown point route')
}
async function snapshots(
  db: QdrantDatabase,
  key: string | undefined,
  route: string[],
  req: IncomingMessage,
  bytes: Buffer,
  url: URL,
) {
  const [action] = route
  if (!route.length) {
    if (req.method === 'POST') return db.createSnapshot(key)
    if (req.method === 'GET') return db.listSnapshots(key)
  }
  if (route.length === 1) {
    if (req.method === 'GET') return db.readSnapshot(action, key)
    if (req.method === 'DELETE') return db.deleteSnapshot(action, key)
    if (action === 'upload' && req.method === 'POST' && key != null) {
      const type = req.headers['content-type'] ?? ''
      if (type.startsWith('multipart/form-data')) {
        const form = await new Response(new Uint8Array(bytes), {
          headers: { 'content-type': type },
        }).formData()
        const file = form.get('snapshot')
        check(file instanceof Blob, 'Expected snapshot file')
        bytes = Buffer.from(await file.arrayBuffer())
      }
      return db.restoreSnapshot(bytes, {
        collection: key,
        overwrite: true,
        checksum: url.searchParams.get('checksum') ?? undefined,
      })
    }
    if (action === 'recover' && req.method === 'PUT' && key != null) {
      const { location, checksum } = json(bytes)
      string(location, 'Snapshot location')
      check(checksum == null || typeof checksum === 'string', 'Expected checksum')
      const match = /^snapshot:\/\/([^/]+)\/([^/]+)$/.exec(location)
      const data = db.readSnapshot(
        match ? decodeURIComponent(match[2]) : location,
        match ? decodeURIComponent(match[1]) : key,
      )
      return db.restoreSnapshot(data, { collection: key, overwrite: true, checksum: checksum ?? undefined })
    }
  }
  throw new QdrantError(404, 'Unknown snapshot route')
}
async function dispatch(db: QdrantDatabase, parts: string[], req: IncomingMessage, bytes: Buffer, url: URL) {
  const { method } = req
  const [root, key, section, sub] = parts
  if (root === 'snapshots') return snapshots(db, undefined, parts.slice(1), req, bytes, url)
  if (parts.length === 1 && method === 'GET') {
    if (root === 'aliases') return db.getAliases()
    if (root === 'collections') return db.getCollections()
    if (root === 'cluster') return { status: 'disabled' }
  }
  if (
    root === 'cluster' &&
    ((method === 'POST' && key === 'recover') || (method === 'DELETE' && key === 'peer'))
  )
    throw new QdrantError(405, 'Cluster changes are unavailable in standalone mode')
  if (root !== 'collections' || !key) throw new QdrantError(404, 'Unknown endpoint')
  if (section === 'snapshots') return snapshots(db, key, parts.slice(3), req, bytes, url)
  const data = json(bytes)
  const request = <T>() => data as T
  if (parts.length === 2) {
    if (method === 'POST' && key === 'aliases') return db.updateCollectionAliases(request())
    if (method === 'GET') return db.getCollection(key)
    if (method === 'PUT') return db.createCollection(key, request())
    if (method === 'PATCH') return db.updateCollection(key, request())
    if (method === 'DELETE') return db.deleteCollection(key)
  }
  if (section === 'points') return pointRoute(db, key, parts.slice(3).join('/'), method!, data)
  if (parts.length === 3) {
    if (section === 'exists' && method === 'GET') return db.collectionExists(key)
    if (section === 'aliases' && method === 'GET') return db.getCollectionAliases(key)
    if (section === 'facet' && method === 'POST') return db.facet(key, request())
    if (section === 'index' && method === 'PUT') return db.createPayloadIndex(key, request())
    if (section === 'optimizations' && method === 'GET')
      return db.getOptimizations(key, { with: url.searchParams.get('with') ?? undefined })
    if (section === 'cluster' && method === 'GET') {
      const points_count = db.getCollection(key).points_count
      return {
        peer_id: 1,
        shard_count: 1,
        local_shards: [{ shard_id: 0, points_count, state: 'Active' }],
        remote_shards: [],
        shard_transfers: [],
      }
    }
  }
  if (parts.length === 4) {
    if (section === 'index' && method === 'DELETE') return db.deletePayloadIndex(key, sub)
    if (section === 'vectors' && method === 'PUT') return db.createVectorName(key, sub, request())
    if (section === 'vectors' && method === 'DELETE') return db.deleteVectorName(key, sub)
  }
  throw new QdrantError(404, 'Unknown collection route')
}

function authenticated(req: IncomingMessage, expected: Buffer) {
  const value = req.headers['api-key'] ?? req.headers.authorization?.match(/^Bearer (.+)$/i)?.[1]
  if (typeof value !== 'string') return false
  const actual = Buffer.from(value)
  return expected.length === actual.length && timingSafeEqual(actual, expected)
}
export async function startServer(options: ServerOptions = {}) {
  const { host = '127.0.0.1', port = 6333, maxBodyBytes = 32 * 1024 * 1024, apiKey } = options
  integer(maxBodyBytes, 'Maximum body size', 1)
  check(integer(port, 'Port') <= 65535, 'Invalid port')
  check(!options.database || options.path == null, 'Choose database or path')
  if (apiKey != null) string(apiKey, 'API key')
  const expected = apiKey ? Buffer.from(apiKey) : undefined
  const db = options.database ?? openDatabase(options)
  let requests = 0
  const server = httpServer(async (req, res) => {
    const start = performance.now()
    const elapsed = () => (performance.now() - start) / 1000
    requests++
    res.setHeader('server', 'qdrant-typescript/0.1.0')
    res.setHeader('content-type', 'application/json')
    try {
      const url = new URL(req.url ?? '/', 'http://localhost')
      const parts = (req.url ?? '/').split('?')[0].split('/').filter(Boolean).map(decodeURIComponent)
      if (parts.some((s) => s === '.' || s === '..')) throw new QdrantError(422, 'Invalid path segment')
      const route = parts.join('/')
      if (req.method === 'GET' && ['healthz', 'livez', 'readyz'].includes(route)) {
        res.setHeader('content-type', 'text/plain; charset=utf-8')
        if (db.closed) res.statusCode = 503
        res.end(
          db.closed
            ? 'database closed'
            : route === 'readyz'
              ? 'all shards are ready'
              : 'healthz check passed',
        )
        return
      }
      if (expected && !authenticated(req, expected)) throw new QdrantError(403, 'Valid API key required')
      if (!route && req.method === 'GET') {
        res.end(
          serialize({ title: 'qdrant - vector search engine', version: apiVersion, commit: apiRevision }),
        )
        return
      }
      if (route === 'metrics' && req.method === 'GET') {
        res.setHeader('content-type', 'text/plain; version=0.0.4')
        res.end(
          'qdrant_typescript_requests_total ' +
            requests +
            '\nqdrant_typescript_collections ' +
            db.getCollections().collections.length +
            '\n',
        )
        return
      }
      if (parts[0] === 'collections' && parts[1])
        validate(Buffer.byteLength(parts[1]) <= 255, 'Invalid collection name')
      const timeout = url.searchParams.get('timeout')
      if (timeout != null)
        validate(/^\d+$/.test(timeout) && Number(timeout) > 0, 'timeout: value ' + timeout + ' invalid')
      if (timeout != null && parts[0] === 'collections' && parts[1] && db.collectionExists(parts[1]).exists) {
        const cfg = db.getCollection(parts[1]).config.strict_mode_config
        if (cfg?.enabled && typeof cfg.max_timeout === 'number')
          check(Number(timeout) <= cfg.max_timeout, 'Request exceeds maximum timeout')
      }
      const wait = url.searchParams.get('wait')
      check(wait == null || ['true', 'false'].includes(wait), 'Invalid wait parameter')
      const bytes = await body(req, maxBodyBytes)
      const result = await dispatch(db, parts, req, bytes, url)
      if (Buffer.isBuffer(result)) {
        res.setHeader('content-type', 'application/octet-stream')
        res.end(result)
        return
      }
      if (wait !== 'true') {
        for (const row of Array.isArray(result) ? result : [result]) {
          if (object(row) && 'operation_id' in row && row.status === 'completed') row.status = 'acknowledged'
        }
      }
      res.end(serialize({ result, status: 'ok', time: elapsed() }))
    } catch (reason) {
      const error =
        reason instanceof QdrantError
          ? reason
          : reason instanceof URIError || reason instanceof TypeError || reason instanceof RangeError
            ? new QdrantError(400, 'Invalid request')
            : new QdrantError(500, 'Internal server error')
      if (!(reason instanceof QdrantError)) options.onError?.(reason)
      if (error instanceof RateLimitError) res.setHeader('retry-after', String(error.retryAfter))
      res.statusCode = error.status
      res.end(serialize({ status: { error: error.message }, time: elapsed() }))
    }
  })
  try {
    server.listen(port, host)
    await once(server, 'listening')
  } catch (error) {
    if (!options.database) db.close()
    throw error
  }
  const address = server.address()
  if (!address || typeof address === 'string') throw new Error('Missing HTTP address')
  const url =
    'http://' +
    (address.family === 'IPv6' ? '[' + address.address + ']' : address.address) +
    ':' +
    address.port
  let closing: Promise<void> | undefined
  const close = () =>
    (closing ??= new Promise<void>((resolve, reject) => {
      server.close((error) => {
        if (!options.database) db.close()
        if (error) reject(error)
        else resolve()
      })
    }))
  return { server, db, url, port: address.port, close, [Symbol.asyncDispose]: close }
}
