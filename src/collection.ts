import {
  check,
  compareId,
  finite,
  integer,
  own,
  pointId,
  validate,
  string,
  type StoredPoint,
} from './core.js'
import { compile, isGeo, list, timestamp, tokens, type Predicate } from './filter.js'
import { fields, path, type Path } from './paths.js'
import type {
  CollectionConfig,
  FacetValue,
  FieldSchema,
  FieldType,
  Filter,
  OrderBy,
  Payload,
  PointId,
  SparseVector,
} from './types.js'
import { Limits } from './limits.js'
import { Hnsw } from './hnsw.js'
import { denseParams, isSparse, metric, multi, validateConfig } from './vectors.js'

type Postings<T> = Map<T, Set<PointId>>
function update<T>(index: Postings<T>, key: T, id: PointId, add: boolean) {
  let ids = index.get(key)
  if (add) {
    if (!ids) {
      ids = new Set()
      index.set(key, ids)
    }
    ids.add(id)
  } else if (ids) {
    ids.delete(id)
    if (!ids.size) index.delete(key)
  }
}

export interface Definition {
  segment: string
  name: string
  config: CollectionConfig
  schema: Record<string, FieldSchema>
  version: number
  created: string
}
function accepts(type: FieldType, v: unknown) {
  switch (type) {
    case 'integer':
      return Number.isSafeInteger(v)
    case 'float':
      return finite(v)
    case 'bool':
      return typeof v === 'boolean'
    case 'geo':
      return isGeo(v)
    case 'datetime':
      return finite(timestamp(v))
    case 'uuid':
      return typeof v === 'string' && /^[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12}$/i.test(v)
    default:
      return typeof v === 'string'
  }
}
class FieldIndex {
  readonly type: FieldType
  readonly params: Payload
  readonly parts: Path
  readonly postings: Postings<FacetValue> = new Map()
  readonly lengths = new Map<PointId, number>()
  readonly frequencies = new Map<PointId, Map<string, number>>()
  totalLength = 0
  points = 0

  constructor(key: string, schema: FieldSchema) {
    this.parts = path(key)
    this.type = typeof schema === 'string' ? schema : schema?.type
    check(
      ['integer', 'float', 'bool', 'text', 'keyword', 'uuid', 'geo', 'datetime'].includes(this.type),
      'Unknown payload index type',
    )
    this.params = typeof schema === 'string' ? {} : { ...schema }
    if (this.params.nested != null) {
      string(this.params.nested, 'Nested field')
      const nested = this.params.nested.replace(/\[\]$/, '') + '[]'
      check(
        !this.params.is_tenant &&
          key.startsWith(nested + '.') &&
          this.parts.filter((s) => s === null).length === 1,
        'Invalid nested index',
      )
      this.params.nested = nested
    }
    validate(
      this.type !== 'integer' || this.params.range !== false || this.params.lookup !== false,
      "Validation error: the 'lookup' and 'range' capabilities can't be both disabled",
    )
    if (this.type === 'text') {
      const opts = this.params
      check(
        ['word', 'whitespace', 'prefix', 'multilingual', 'code'].includes(String(opts.tokenizer ?? 'word')),
        'Unsupported tokenizer',
      )
      for (const k of ['min_token_len', 'max_token_len'])
        if (opts[k] != null) integer(opts[k] as number, k, 1)
    }
  }
  update(point: StoredPoint, add: boolean) {
    const values = fields(point.payload, this.parts).filter((v) => accepts(this.type, v))
    if (!values.length) return
    this.points += add ? 1 : -1
    const id = point.id
    if (this.type === 'text') {
      if (add) {
        const words = values.flatMap((v) => tokens(v as string, this.params, true))
        const freq = new Map<string, number>()
        for (const word of words) freq.set(word, (freq.get(word) ?? 0) + 1)
        this.frequencies.set(id, freq)
        this.totalLength += words.length
        this.lengths.set(id, words.length)
        for (const term of freq.keys()) update(this.postings, term, id, true)
      } else {
        for (const term of this.frequencies.get(id)?.keys() ?? []) update(this.postings, term, id, false)
        this.totalLength -= this.lengths.get(id) ?? 0
        this.lengths.delete(id)
        this.frequencies.delete(id)
      }
    } else if (this.type !== 'geo') {
      for (const value of new Set(values)) update(this.postings, value as FacetValue, id, add)
    }
  }
  bm25(query: string, k1 = 1.2, b = 0.75) {
    check(this.type === 'text' && this.params.scoring, 'The selected text index does not score')
    validate(
      typeof query === 'string' && finite(k1) && k1 >= 0 && finite(b) && b >= 0 && b <= 1,
      'Invalid BM25 parameters',
    )
    const scores = new Map<PointId, number>()
    const avg = this.totalLength / this.points
    for (const term of tokens(query, this.params, true)) {
      const docs = this.postings.get(term)
      if (!docs) continue
      const idf = Math.log(1 + (this.points - docs.size + 0.5) / (docs.size + 0.5))
      for (const id of docs) {
        const tf = this.frequencies.get(id)!.get(term)!
        const norm = 1 - b + (b * this.lengths.get(id)!) / avg
        scores.set(id, (scores.get(id) ?? 0) + (idf * tf * (k1 + 1)) / (tf + k1 * norm))
      }
    }
    return scores
  }
}

export type Lookup = (name: string) => Collection

// Search the old graph while a replacement is built. Changes after the
// snapshot belong to both indexes, including updates to points yet to be added.
class DenseIndex {
  readonly graph: Hnsw
  readonly pending = new Set<PointId>()
  stale = 0
  refresh?: { rows: Iterator<StoredPoint>; next: DenseIndex }

  constructor(graph: Hnsw) {
    this.graph = graph
  }
  get count() {
    return this.graph.count - this.stale
  }
  change(id: PointId, had: boolean, has: boolean) {
    if (had && !this.pending.has(id)) this.stale++
    if (has) this.pending.add(id)
    else this.pending.delete(id)
    this.refresh?.next.change(id, had, has)
  }
  add(point: StoredPoint, key: string) {
    const vector = own(point.vectors, key)
    if (Array.isArray(vector) && !multi(vector)) this.graph.add(point.id, vector)
  }
}

export class Collection {
  readonly def: Definition
  readonly limits: Limits
  readonly points = new Map<PointId, StoredPoint>()
  #sortedIds?: PointId[]
  #graphs = new Map<string, DenseIndex>()
  readonly indexes = new Map<string, FieldIndex>()
  readonly sparse = new Map<string, Postings<number>>()
  readonly sparseCounts = new Map<string, number>()
  constructor(def: Definition, points: Iterable<StoredPoint> = []) {
    validateConfig(def.config)
    this.def = def
    this.limits = new Limits(def.config)
    for (const [key, schema] of Object.entries(def.schema)) this.indexes.set(key, new FieldIndex(key, schema))
    for (const key of Object.keys(def.config.sparse_vectors ?? {})) this.sparse.set(key, new Map())
    for (const p of points) this.replace(p.id, p)
  }
  get config() {
    return this.def.config
  }
  text = (key: string) => {
    const field = this.indexes.get(key)
    return field?.type === 'text' ? field.params : undefined
  }
  private index(p: StoredPoint, add: boolean) {
    this.limits.record(p, add ? 1 : -1)
    for (const field of this.indexes.values()) field.update(p, add)
    for (const [key, index] of this.sparse) {
      const vector = own(p.vectors, key)
      if (isSparse(vector) && vector.indices.length) {
        this.sparseCounts.set(key, (this.sparseCounts.get(key) ?? 0) + (add ? 1 : -1))
        for (const dim of vector.indices) update(index, dim, p.id, add)
      }
    }
  }
  replace(id: PointId, next?: StoredPoint) {
    const old = this.points.get(id)
    if (Boolean(old) !== Boolean(next)) this.#sortedIds = undefined
    for (const [key, index] of this.#graphs) {
      const before = old && own(old.vectors, key)
      const after = next && own(next.vectors, key)
      if (before !== after) {
        index.change(id, before !== undefined, after !== undefined)
        if (!index.count && !index.pending.size) this.#graphs.delete(key)
      }
    }
    if (old) this.index(old, false)
    if (next) {
      this.points.set(id, next)
      this.index(next, true)
    } else this.points.delete(id)
  }
  buildGraph(key: string) {
    const params = denseParams(this.config, key)
    check(params && !params.multivector_config, 'HNSW requires a single dense vector')
    const settings = { ...this.config.hnsw_config, ...params.hnsw_config }
    const graph = new Hnsw(
      metric(this.config, key),
      Number(settings.m ?? 16),
      Number(settings.ef_construct ?? 100),
    )
    const index = new DenseIndex(graph)
    for (const point of this.points.values()) index.add(point, key)
    this.#graphs.set(key, index)
    return index
  }
  private refresh(key: string, index: DenseIndex) {
    const { graph } = index
    if (!index.refresh) {
      if (Math.max(index.pending.size, index.stale) < Math.max(64, graph.count / 10)) return index
      index.refresh = {
        rows: [...this.points.values()].values(),
        next: new DenseIndex(new Hnsw(graph.distance, graph.m, graph.ef)),
      }
    }
    // Bound synchronous work per search. No timers survive a closed database.
    const { rows, next } = index.refresh
    const until = performance.now() + 2
    for (let i = 0; i < 32; i++) {
      const row = rows.next()
      if (row.done) {
        this.#graphs.set(key, next)
        return next
      }
      next.add(row.value, key)
      if (performance.now() >= until) break
    }
    return index
  }
  approximate(
    key: string,
    vector: number[],
    ef: number,
    minimum: number,
    filter: Filter | undefined,
    match: Predicate,
  ) {
    const params = denseParams(this.config, key)
    if (!params || (params.hnsw_config?.m ?? this.config.hnsw_config?.m) === 0) return
    const width = Math.max(ef, minimum)
    if (this.points.size <= width * 2) return
    const subset = filter && this.candidateIds(filter)
    if (subset && (subset.size <= width * 2 || subset.size * 4 < this.points.size)) return
    const index = this.refresh(key, this.#graphs.get(key) ?? this.buildGraph(key))
    if (index.count <= width * 2) return
    const accepts = filter
      ? (id: PointId) => {
          if (index.pending.has(id) || (subset && !subset.has(id))) return false
          const point = this.points.get(id)
          return !!point && Object.hasOwn(point.vectors, key) && match(point)
        }
      : undefined
    const ids = index.graph.search(vector, width, accepts)
    if (filter && ids.size < width) return
    // Ranking reads current vectors. A point may have lost just this field.
    if (index.stale) {
      for (const id of ids) {
        const point = this.points.get(id)
        if (!point || !Object.hasOwn(point.vectors, key)) ids.delete(id)
      }
    }
    for (const id of index.pending) ids.add(id)
    return ids.size >= minimum ? ids : undefined
  }
  sparseQuery(key: string, vector: SparseVector, filter?: Filter) {
    const index = this.sparse.get(key)!
    const corpus = filter
      ? new Set(
          Array.from(
            this.matching(filter, undefined, (p) => Object.hasOwn(p.vectors, key)),
            (p) => p.id,
          ),
        )
      : undefined
    const count = corpus?.size ?? this.sparseCounts.get(key) ?? 0
    const idf = this.config.sparse_vectors?.[key].modifier?.toLowerCase() === 'idf'
    const ids = new Set<PointId>()
    const values = vector.indices.map((dim, i) => {
      const matches = index.get(dim)
      if (matches) for (const id of matches) ids.add(id)
      let n = 0
      if (corpus && matches) {
        for (const id of matches) if (corpus.has(id)) n++
      } else n = matches?.size ?? 0
      return vector.values[i] * (idf ? Math.log(1 + (count - n + 0.5) / (n + 0.5)) : 1)
    })
    return { ids, vector: { indices: vector.indices, values } }
  }
  filter(filter?: Filter, write = false) {
    const predicate = compile(filter, this.text)
    const strict = this.config.strict_mode_config
    if (!filter || !strict?.enabled) return predicate
    const requireIndex =
      strict[write ? 'unindexed_filtering_update' : 'unindexed_filtering_retrieve'] === false
    let count = 0
    const visit = (f: Filter, prefix = '') => {
      for (const part of [f.must, f.must_not, f.should, f.min_should?.conditions])
        for (const cond of list(part)) {
          count++
          if ('nested' in cond)
            visit(cond.nested.filter, prefix + cond.nested.key.replace(/\[\]$/, '') + '[].')
          else if ('key' in cond) {
            const key = prefix + cond.key
            const field = this.indexes.get(key)
            const m = cond.match
            if (requireIndex) {
              check(!m || !('substring' in m), 'Substring matching is not allowed')
              check(
                field &&
                  (!m || !('prefix' in m) || field.params.prefix === true) &&
                  (!m || !('phrase' in m) || field.params.phrase_matching === true) &&
                  (!cond.range || field.params.range !== false) &&
                  (!m || field.params.lookup !== false),
                'Index required but not found for ' +
                  key +
                  '. Help: Create an index with the required capability.',
              )
            }
            if (m && finite(strict.condition_max_size)) {
              const length = 'any' in m ? m.any.length : 'except' in m ? m.except.length : 0
              check(length <= strict.condition_max_size, 'Condition size limit exceeded')
            }
          } else if ('must' in cond || 'should' in cond || 'must_not' in cond || 'min_should' in cond)
            visit(cond, prefix)
        }
    }
    visit(filter)
    if (finite(strict.filter_max_conditions))
      check(count <= strict.filter_max_conditions, 'Filter condition limit exceeded')
    return predicate
  }
  private candidateIds(filter?: Filter, base?: ReadonlySet<PointId>) {
    let ids = base
    for (const condition of list(filter?.must)) {
      let possible: ReadonlySet<PointId> | undefined
      if ('has_id' in condition) possible = new Set(condition.has_id.map(pointId))
      if ('key' in condition && condition.match && Object.keys(condition).length === 2) {
        const field = this.indexes.get(condition.key)
        const match = condition.match
        if (
          field &&
          'value' in match &&
          ['bool', 'integer', 'keyword', 'float'].includes(field.type) &&
          accepts(field.type, match.value)
        ) {
          possible = field.postings.get(match.value) ?? new Set()
        }
      }
      if (possible && (!ids || possible.size < ids.size)) ids = possible
    }
    return ids
  }
  *matching(filter?: Filter, base?: ReadonlySet<PointId>, extra?: Predicate) {
    const test = this.filter(filter)
    const ids = this.candidateIds(filter, base)
    if (ids) {
      for (const id of ids) {
        const p = this.points.get(id)
        if (p && (!base || base === ids || base.has(id)) && test(p) && (!extra || extra(p))) yield p
      }
    } else for (const p of this.points.values()) if (test(p) && (!extra || extra(p))) yield p
  }

  get orderedIds(): readonly PointId[] {
    return (this.#sortedIds ??= [...this.points.keys()].sort(compareId))
  }
  *inIdOrder(filter?: Filter, from?: PointId, test = this.filter(filter)) {
    // Sort small posting lists directly. Broad filters can stop partway through the cached order.
    const subset = this.candidateIds(filter)
    const ids = subset && subset.size * 8 < this.points.size ? [...subset].sort(compareId) : this.orderedIds
    let lo = 0,
      hi = ids.length
    if (from !== undefined) {
      while (lo < hi) {
        const mid = lo + Math.floor((hi - lo) / 2)
        if (compareId(ids[mid], from) < 0) lo = mid + 1
        else hi = mid
      }
    }
    for (let i = lo; i < ids.length; i++) {
      const p = this.points.get(ids[i])
      if (p && test(p)) yield p
    }
  }
  page(filter: Filter | undefined, from: PointId | undefined, limit: number) {
    const points: StoredPoint[] = []
    for (const p of this.inIdOrder(filter, from)) {
      if (points.length === limit) return { points, next_page_offset: p.id }
      points.push(p)
    }
    return { points, next_page_offset: null }
  }
  ordered(rows: Iterable<StoredPoint>, order?: OrderBy) {
    if (order == null)
      return [...rows]
        .sort((a, b) => compareId(a.id, b.id))
        .map((point) => ({ point, order_value: undefined as number | undefined }))
    const { key, direction = 'asc', start_from } = typeof order === 'string' ? { key: order } : order
    string(key, 'Order key')
    const index = this.indexes.get(key)
    check(
      index && ['integer', 'float', 'datetime'].includes(index.type) && index.params.range !== false,
      'A range index is required for ' + key,
    )
    check(direction === 'asc' || direction === 'desc', 'Invalid order direction')
    const dir = direction === 'asc' ? 1 : -1
    const number = (v: unknown) => (index.type === 'datetime' ? timestamp(v) / 1000 : finite(v) ? v : NaN)
    const start = start_from == null ? undefined : number(start_from)
    check(start === undefined || finite(start), 'Invalid start_from')
    const result: { point: StoredPoint; order_value: number }[] = []
    for (const point of rows)
      for (const value of new Set(fields(point.payload, index.parts))) {
        const v = number(value)
        if (finite(v) && (start === undefined || (v - start) * dir >= 0))
          result.push({ point, order_value: v })
      }
    return result.sort((a, b) => dir * (a.order_value - b.order_value) || compareId(a.point.id, b.point.id))
  }

  info() {
    const { config } = this
    const {
      vectors = {},
      sparse_vectors,
      metadata,
      hnsw_config,
      optimizers_config,
      wal_config,
      quantization_config,
      strict_mode_config,
    } = config
    const payload_schema = Object.fromEntries(
      [...this.indexes].map(([key, i]) => [
        key,
        {
          data_type: i.type,
          points: i.points,
          ...(Object.keys(i.params).length ? { params: i.params } : {}),
        },
      ]),
    )
    return structuredClone({
      status: 'green',
      optimizer_status: 'ok',
      indexed_vectors_count: [...this.#graphs.values()].reduce((n, index) => n + index.count, 0),
      points_count: this.points.size,
      segments_count: 1,
      config: {
        params: {
          vectors,
          shard_number: 1,
          replication_factor: 1,
          write_consistency_factor: 1,
          ...(config.read_fan_out_factor != null ? { read_fan_out_factor: config.read_fan_out_factor } : {}),
          ...(config.read_fan_out_delay_ms != null
            ? { read_fan_out_delay_ms: config.read_fan_out_delay_ms }
            : {}),
          on_disk_payload: config.on_disk_payload ?? true,
          ...(sparse_vectors ? { sparse_vectors } : {}),
        },
        hnsw_config: {
          m: 16,
          ef_construct: 100,
          full_scan_threshold: 10000,
          max_indexing_threads: 0,
          on_disk: false,
          ...hnsw_config,
        },
        optimizer_config: {
          deleted_threshold: 0.2,
          vacuum_min_vector_number: 1000,
          default_segment_number: 1,
          max_segment_size: null,
          memmap_threshold: null,
          indexing_threshold: 10000,
          flush_interval_sec: 5,
          max_optimization_threads: null,
          ...optimizers_config,
        },
        wal_config: { wal_capacity_mb: 32, wal_segments_ahead: 0, wal_retain_closed: 1, ...wal_config },
        quantization_config: quantization_config ?? null,
        ...(config.rescoring_strategy && config.rescoring_strategy !== 'auto'
          ? { rescoring_strategy: config.rescoring_strategy }
          : {}),
        ...(strict_mode_config ? { strict_mode_config } : {}),
        ...(metadata ? { metadata } : {}),
      },
      payload_schema,
      update_queue: { length: 0 },
      created_at: this.def.created,
    })
  }
}
