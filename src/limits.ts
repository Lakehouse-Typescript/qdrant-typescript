import {
  check,
  finite,
  integer,
  object,
  own,
  pointId,
  QdrantError,
  serialize,
  type StoredPoint,
} from './core.js'
import { list } from './filter.js'
import type { Collection } from './collection.js'
import type { Changes } from './mutations.js'
import type { CollectionConfig, Filter, Operation, Payload, QueryRequest, Vector } from './types.js'
import { denseParams, isSparse, multi } from './vectors.js'

export class RateLimitError extends QdrantError {
  readonly retryAfter: number
  constructor(reason: string, seconds: number) {
    super(429, 'Rate limiting exceeded: ' + reason)
    this.retryAfter = seconds
  }
}

class Bucket {
  #capacity: number
  #available: number
  #updated = performance.now()
  constructor(capacity: number) {
    this.#capacity = this.#available = integer(capacity, 'Rate limit', 1)
  }
  consume(kind: string, cost: number) {
    const now = performance.now()
    const max = this.#capacity
    this.#available = Math.min(max, this.#available + ((now - this.#updated) * max) / 60000)
    this.#updated = now
    const prefix = kind + ' rate limit exceeded'
    if (cost > max)
      throw new RateLimitError(
        prefix + ', request larger than rate limiter capacity, please try to split your request',
        60,
      )
    if (cost > this.#available) {
      const seconds = Math.ceil(((cost - this.#available) * 60) / max)
      throw new RateLimitError(
        prefix +
          ': Operation requires ' +
          cost +
          ' tokens but only ' +
          this.#available.toFixed(1) +
          ' were available. Retry after ' +
          seconds +
          's',
        seconds,
      )
    }
    this.#available -= cost
  }
}
function limited(actual: number | undefined, limit: unknown, label: string) {
  if (actual != null && finite(limit))
    check(actual <= limit, 'Limit exceeded ' + actual + ' > ' + limit + ' for "' + label + '"')
}
function isScoped(c: Collection, filter?: Filter) {
  return list(filter?.must).some(
    (cond) =>
      'key' in cond &&
      c.indexes.get(cond.key)?.params.is_tenant === true &&
      cond.match &&
      ('value' in cond.match || 'any' in cond.match),
  )
}
function filterCount(filter?: Filter) {
  return (
    list(filter?.must).length +
    list(filter?.must_not).length +
    list(filter?.should).length +
    (filter?.min_should?.conditions?.length ?? 0)
  )
}
function vectorBytes(v: Vector) {
  if (isSparse(v)) return v.indices.length * 8
  return multi(v) ? v.length * v[0].length * 4 : v.length * 4
}
function sizeOf(p: StoredPoint, disk: boolean) {
  const bytes = Object.keys(p.payload).length ? Buffer.byteLength(serialize(p.payload)) : 0
  return {
    payload: disk ? Math.ceil(bytes / 4096) * 4096 : bytes,
    vectors: Object.values(p.vectors).reduce((n, v) => n + vectorBytes(v), 0),
  }
}

export class Limits {
  readonly config?: Payload
  #reads?: Bucket
  #writes?: Bucket
  #payload = 0
  #vectors = 0
  #measure = false
  #disk = false
  constructor(collection: CollectionConfig) {
    const cfg = collection.strict_mode_config
    if (!cfg?.enabled) return
    this.config = cfg
    if (finite(cfg.read_rate_limit)) this.#reads = new Bucket(cfg.read_rate_limit)
    if (finite(cfg.write_rate_limit)) this.#writes = new Bucket(cfg.write_rate_limit)
    this.#measure =
      finite(cfg.max_collection_payload_size_bytes) || finite(cfg.max_collection_vector_size_bytes)
    this.#disk = collection.on_disk_payload === true
  }
  record(p: StoredPoint, delta: number) {
    if (!this.#measure) return
    const size = sizeOf(p, this.#disk)
    this.#payload += size.payload * delta
    this.#vectors += size.vectors * delta
  }
  read(c: Collection, filter: Filter | undefined, limit?: number, cost = 1, inner = false) {
    const cfg = this.config
    if (!cfg) return
    limited(limit, cfg.max_query_limit, 'limit')
    if (!inner && cfg.require_tenant_filter && [...c.indexes.values()].some((i) => i.params.is_tenant)) {
      check(isScoped(c, filter), 'Request is not restricted to tenants')
    }
    this.#reads?.consume('Read', cost + filterCount(filter))
  }
  retrieve(count: number) {
    this.#reads?.consume('Read', Math.max(1, count))
  }
  query(c: Collection, req: QueryRequest, limit: number, inner: boolean) {
    const cfg = this.config
    if (!cfg) return
    const { params, query: q, using: key = '' } = req
    let cost = 1
    if (this.#reads) {
      if (object(q) && 'recommend' in q && q.recommend?.strategy === 'best_score')
        cost = Math.max(1, (q.recommend.positive?.length ?? 0) + (q.recommend.negative?.length ?? 0))
      else {
        const x = object(q) && 'nearest' in q ? q.nearest : q
        const v =
          typeof x === 'number' || typeof x === 'string' || typeof x === 'bigint'
            ? c.points.get(pointId(x))?.vectors[key]
            : x
        if (Array.isArray(v) && Array.isArray(v[0])) cost = v.length
      }
    }
    this.read(c, req.filter, limit, cost, inner)
    limited(params?.hnsw_ef, cfg.search_max_hnsw_ef, 'hnsw_ef')
    const oversampling = params?.quantization?.oversampling
    if (finite(oversampling)) limited(oversampling, cfg.search_max_oversampling, 'oversampling')
    if (cfg.search_allow_exact === false) {
      check(!params?.exact, 'Exact search disabled by strict mode')
      const vector = denseParams(c.config, key)
      const hnsw = { ...c.config.hnsw_config, ...vector?.hnsw_config }
      if (q != null && vector && hnsw.m === 0 && !list(req.prefetch).length) {
        check(
          Number(hnsw.payload_m) > 0 && isScoped(c, req.filter),
          "Request is forbidden on '" +
            key +
            "' because global vector indexing is disabled (hnsw_config.m = 0). Help: Use tenant-specific filter, enable global vector indexing or enable strict mode `search_allow_exact` option",
        )
      }
    }
  }
  batch(length: number) {
    limited(length, this.config?.search_max_batchsize, 'search batch size')
  }
  index(c: Collection, key: string) {
    const max = this.config?.max_payload_index_count
    if (finite(max))
      check(
        c.indexes.has(key) || c.indexes.size < max,
        'Collection already has the maximum number of payload indices (' +
          max +
          '). Help: Please delete an existing index before creating a new one.',
      )
  }
  writes(c: Collection, operations: Operation[], changes: Changes) {
    const cfg = this.config
    if (!cfg) return
    let cost = 0,
      upsert = false
    for (const op of operations) {
      const body = Object.values(op)[0]
      const count = body.points?.length ?? body.batch?.ids?.length ?? (body.filter ? 5 : 1)
      cost += Math.max(1, count)
      if ('upsert' in op) {
        upsert = true
        limited(count, cfg.upsert_max_batchsize, 'upsert batch size')
      } else if ('update_vectors' in op) limited(count, cfg.upsert_max_batchsize, 'vector update limit')
    }
    this.#changes(c, changes, cost, upsert)
  }
  matrixWrite(c: Collection, count: number, changes: Changes) {
    if (!this.config) return
    limited(count, this.config.upsert_max_batchsize, 'upsert batch size')
    this.#changes(c, changes, count, true)
  }
  #changes(c: Collection, changes: Changes, cost: number, upsert: boolean) {
    const cfg = this.config!
    let count = c.points.size,
      payload = this.#payload,
      vectors = this.#vectors
    for (const [id, next] of changes) {
      const old = c.points.get(id)
      if (old) count--
      if (next) count++
      if (this.#measure) {
        if (old) {
          const size = sizeOf(old, this.#disk)
          payload -= size.payload
          vectors -= size.vectors
        }
        if (next) {
          const size = sizeOf(next, this.#disk)
          payload += size.payload
          vectors += size.vectors
        }
      }
      if (next)
        for (const [key, vector] of Object.entries(next.vectors)) {
          if (vector === old?.vectors[key]) continue
          const opts = isSparse(vector) ? cfg.sparse_config : cfg.multivector_config
          const params = object(opts) ? own(opts, key) : undefined
          if (!object(params)) continue
          if (isSparse(vector) && finite(params.max_length))
            check(
              vector.indices.length <= params.max_length,
              "Sparse vector '" + key + "' has a limit of " + params.max_length + ' indices',
            )
          else if (Array.isArray(vector) && multi(vector) && finite(params.max_vectors))
            check(
              vector.length <= params.max_vectors,
              "Multivector '" +
                key +
                "' has a limit of " +
                params.max_vectors +
                ' vectors, but ' +
                vector.length +
                ' were provided!',
            )
        }
    }
    if (upsert && finite(cfg.max_points_count))
      check(
        count <= cfg.max_points_count && c.points.size < cfg.max_points_count,
        'Max points count limit of ' + cfg.max_points_count + ' reached!',
      )
    const maxV = cfg.max_collection_vector_size_bytes,
      maxP = cfg.max_collection_payload_size_bytes
    if (finite(maxV))
      check(
        (vectors <= maxV && (!upsert || this.#vectors < maxV)) || vectors < this.#vectors,
        'Max vector storage size reached',
      )
    if (finite(maxP))
      check(
        (payload <= maxP && (!upsert || this.#payload < maxP)) || payload < this.#payload,
        'Max payload storage size reached',
      )
    this.#writes?.consume('Write', cost)
  }
}
