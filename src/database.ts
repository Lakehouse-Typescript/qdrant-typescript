import { randomUUID } from 'node:crypto'
import { Collection } from './collection.js'
import { check, missing, name, object, own, payload, pointId, QdrantError, string } from './core.js'
import { stage, stageMatrix, type Changes } from './mutations.js'
import { matrixRows } from './matrix.js'
import { projector } from './paths.js'
import { facet, groups, matrix, query, scroll, searchRequest } from './query.js'
import { checksum, pack, Snapshots, unpack } from './snapshots.js'
import { Disk, type Aliases, type Catalog } from './storage.js'
import { denseParams, isDenseConfig, metric } from './vectors.js'
import type {
  AliasAction,
  CollectionConfig,
  DeletePayload,
  DeleteVectors,
  FacetRequest,
  FieldSchema,
  Filter,
  GroupRequest,
  MatrixQuery,
  MatrixRequest,
  MatrixUpsert,
  Operation,
  PointId,
  Projection,
  QueryRequest,
  Recommendation,
  Scroll,
  SearchRequest,
  Selector,
  SetPayload,
  SparseParams,
  UpdateResult,
  UpdateVectors,
  Upsert,
  VectorParams,
} from './types.js'

export interface DatabaseOptions {
  path?: string
}
export interface CollectionUpdate extends Omit<Partial<CollectionConfig>, 'vectors' | 'quantization_config'> {
  quantization_config?: CollectionConfig['quantization_config'] | 'Disabled'
  vectors?: Record<
    string,
    Pick<VectorParams, 'on_disk' | 'hnsw_config'> & {
      quantization_config?: Record<string, unknown> | 'Disabled'
    }
  >
  params?: Pick<
    CollectionConfig,
    | 'on_disk_payload'
    | 'replication_factor'
    | 'write_consistency_factor'
    | 'read_fan_out_factor'
    | 'read_fan_out_delay_ms'
  >
}
export interface CreatePayloadIndexRequest {
  field_name: string
  field_schema: FieldSchema
}

export interface UpdateAliasesRequest {
  actions: readonly AliasAction[]
}

export interface QueryBatch {
  searches: QueryRequest[]
  on_error?: 'fail_batch' | 'fail_query'
}

export class QdrantDatabase {
  #catalog: Catalog = new Map()
  #aliases: Aliases = new Map()
  #disk?: Disk
  #snapshots: Snapshots
  #closed = false

  constructor(options: DatabaseOptions = {}) {
    if (options.path != null && options.path !== ':memory:') {
      string(options.path, 'Data directory')
      this.#disk = new Disk(options.path)
      try {
        this.#disk.load(this.#catalog, this.#aliases)
      } catch (error) {
        this.#disk.close()
        throw error
      }
    }
    this.#snapshots = new Snapshots(this.#disk)
  }
  get closed() {
    return this.#closed
  }
  close() {
    if (this.#closed) return
    this.#disk?.close()
    this.#catalog.clear()
    this.#aliases.clear()
    this.#snapshots.memory.clear()
    this.#closed = true
  }
  [Symbol.dispose]() {
    this.close()
  }
  #ready() {
    if (this.#closed) throw new QdrantError(503, 'Database is closed')
  }
  #get = (key: string) => {
    this.#ready()
    const c = this.#catalog.get(this.#aliases.get(key) ?? key)
    if (!c) throw new QdrantError(404, 'Not found: Collection ' + key + ' not found')
    return c
  }
  getOptimizations(key: string, options: { with?: string } = {}) {
    const c = this.#get(key)
    const fields = new Set((options.with ?? '').split(',').map((s) => s.trim()))
    // Maintenance runs synchronously. Each in-memory collection has a single segment.
    return {
      summary: { queued_optimizations: 0, queued_segments: 0, queued_points: 0, idle_segments: 1 },
      running: [],
      ...(fields.has('queued') ? { queued: [] } : {}),
      ...(fields.has('completed') ? { completed: [] } : {}),
      ...(fields.has('idle_segments')
        ? { idle_segments: [{ uuid: c.def.segment, points_count: c.points.size }] }
        : {}),
    }
  }
  getCollections() {
    this.#ready()
    return { collections: [...this.#catalog.keys()].map((name) => ({ name })) }
  }
  getCollection(key: string) {
    return this.#get(key).info()
  }
  collectionExists(key: string) {
    this.#ready()
    return { exists: this.#catalog.has(key) || this.#aliases.has(key) }
  }
  createCollection(key: string, config: CollectionConfig = {}) {
    this.#ready()
    name(key)
    const c = new Collection({
      name: key,
      config: structuredClone(config),
      schema: {},
      created: new Date().toISOString(),
      segment: randomUUID(),
      version: 0,
    })
    check(!this.#aliases.has(key), 'Collection name is used by an alias')
    if (this.#catalog.has(key)) throw new QdrantError(409, 'Collection ' + key + ' already exists')
    this.#disk?.write(c.def)
    this.#catalog.set(key, c)
    return true
  }
  deleteCollection(key: string) {
    this.#ready()
    if (!this.#catalog.has(key)) return false
    this.#disk?.drop(key)
    for (const [alias, target] of this.#aliases) if (target === key) this.#aliases.delete(alias)
    return this.#catalog.delete(key)
  }
  #change(c: Collection, config: CollectionConfig, schema = c.def.schema, remove?: string): UpdateResult {
    const def = structuredClone({ ...c.def, config, schema, version: c.def.version + 1 })
    const points =
      remove == null
        ? c.points.values()
        : [...c.points.values()].map((p) => {
            const vectors = { ...p.vectors }
            delete vectors[remove]
            return { ...p, vectors }
          })
    const updated = new Collection(def, points)
    this.#disk?.write(def, undefined, remove == null ? undefined : updated.points.values())
    this.#catalog.set(def.name, updated)
    return { operation_id: def.version, status: 'completed' }
  }
  updateCollection(key: string, options: CollectionUpdate) {
    const c = this.#get(key)
    const { vectors, sparse_vectors, params, metadata, quantization_config, ...rest } = options
    if (params != null)
      check(
        object(params) &&
          Object.keys(params).every((k) =>
            [
              'on_disk_payload',
              'replication_factor',
              'write_consistency_factor',
              'read_fan_out_factor',
              'read_fan_out_delay_ms',
            ].includes(k),
          ),
        'Invalid collection parameters',
      )
    check(vectors == null || object(vectors), 'Expected vector updates by name')
    check(sparse_vectors == null || object(sparse_vectors), 'Expected sparse vector updates by name')
    const config = structuredClone({ ...c.config, ...rest, ...params })
    if (quantization_config === 'Disabled') delete config.quantization_config
    else if (quantization_config != null) config.quantization_config = quantization_config
    if (metadata != null) {
      payload(metadata)
      config.metadata = Object.fromEntries(
        Object.entries({ ...c.config.metadata, ...metadata }).filter(([, v]) => v !== null),
      )
    }
    for (const key of ['optimizers_config', 'hnsw_config', 'strict_mode_config'] as const) {
      if (options[key])
        config[key] = {
          ...c.config[key],
          ...Object.fromEntries(Object.entries(options[key]).filter(([, v]) => v != null)),
        }
    }
    for (const [key, changes] of Object.entries(vectors ?? {})) {
      const def = denseParams(config, key)
      check(def, 'Not existing vector name error: ' + key)
      check(
        object(changes) &&
          Object.keys(changes).every((k) => ['hnsw_config', 'quantization_config', 'on_disk'].includes(k)),
        'Immutable vector parameters',
      )
      Object.assign(def, changes)
      if (String(changes.quantization_config) === 'Disabled') delete def.quantization_config
    }
    for (const [key, changes] of Object.entries(sparse_vectors ?? {})) {
      const def = own(config.sparse_vectors ?? {}, key)
      check(def, 'Unknown sparse vector')
      check(
        object(changes) && Object.keys(changes).every((k) => ['index', 'modifier'].includes(k)),
        'Invalid sparse vector parameters',
      )
      Object.assign(def, changes)
    }
    this.#change(c, config)
    return true
  }
  createVectorName(key: string, vector: string, spec: { dense: VectorParams } | { sparse: SparseParams }) {
    const c = this.#get(key)
    name(vector)
    const config = structuredClone(c.config)
    check(!denseParams(config, vector) && !own(config.sparse_vectors ?? {}, vector), 'Vector already exists')
    if ('dense' in spec) {
      check(!isDenseConfig(config.vectors), 'Expected named vectors')
      config.vectors = { ...config.vectors, [vector]: spec.dense }
    } else {
      check('sparse' in spec, 'Expected dense or sparse parameters')
      config.sparse_vectors = { ...config.sparse_vectors, [vector]: spec.sparse }
    }
    return this.#change(c, config)
  }
  deleteVectorName(key: string, vector: string) {
    const c = this.#get(key)
    const config = structuredClone(c.config)
    metric(config, vector)
    if (config.vectors && !isDenseConfig(config.vectors)) delete config.vectors[vector]
    else if (vector === '') config.vectors = {}
    if (config.sparse_vectors) delete config.sparse_vectors[vector]
    return this.#change(c, config, c.def.schema, vector)
  }
  buildVectorIndex(key: string, using = '') {
    return this.#get(key).buildGraph(using).count
  }
  createPayloadIndex(key: string, req: CreatePayloadIndexRequest) {
    const c = this.#get(key)
    string(req.field_name, 'Payload index key')
    c.limits.index(c, req.field_name)
    return this.#change(c, c.config, { ...c.def.schema, [req.field_name]: req.field_schema })
  }
  deletePayloadIndex(key: string, field: string) {
    const c = this.#get(key)
    const schema = { ...c.def.schema }
    delete schema[field]
    return this.#change(c, c.config, schema)
  }
  getAliases() {
    this.#ready()
    return {
      aliases: Array.from(this.#aliases, ([alias_name, collection_name]) => ({
        alias_name,
        collection_name,
      })),
    }
  }
  getCollectionAliases(key: string) {
    const c = this.#get(key)
    return { aliases: this.getAliases().aliases.filter((row) => row.collection_name === c.def.name) }
  }
  updateCollectionAliases({ actions }: UpdateAliasesRequest) {
    this.#ready()
    check(Array.isArray(actions), 'Expected alias actions')
    const aliases = new Map(this.#aliases)
    const available = (key: string) => {
      name(key)
      if (this.#catalog.has(key) || aliases.has(key))
        throw new QdrantError(409, 'Name already exists: ' + key)
    }
    for (const action of actions) {
      check(
        Boolean(object(action)) && Object.keys(action).length === 1 && object(Object.values(action)[0]),
        'Invalid alias action',
      )
      if ('create_alias' in action) {
        const { alias_name, collection_name } = action.create_alias
        if (!this.#catalog.has(collection_name))
          throw new QdrantError(404, 'Unknown collection: ' + collection_name)
        available(alias_name)
        aliases.set(alias_name, collection_name)
      } else if ('rename_alias' in action) {
        const { old_alias_name, new_alias_name } = action.rename_alias
        const target = aliases.get(old_alias_name)
        if (!target) throw new QdrantError(404, 'Unknown alias: ' + old_alias_name)
        available(new_alias_name)
        aliases.delete(old_alias_name)
        aliases.set(new_alias_name, target)
      } else if ('delete_alias' in action) aliases.delete(action.delete_alias.alias_name)
      else check(false, 'Unknown alias action')
    }
    this.#disk?.setAliases(aliases)
    this.#aliases = aliases
    return true
  }

  batchUpdate(key: string, req: { operations: Operation[] }) {
    const c = this.#get(key)
    const { changes, results, version } = stage(c, req.operations)
    this.#commit(c, changes, version)
    return results
  }
  #commit(c: Collection, changes: Changes, version: number) {
    this.#disk?.write({ ...c.def, version }, changes)
    for (const [id, next] of changes) c.replace(id, next)
    c.def.version = version
  }
  /** Atomically write a point for each row of a dense matrix. */
  upsertMatrix(key: string, req: MatrixUpsert): UpdateResult {
    const c = this.#get(key)
    check(object(req), 'Expected a matrix upsert')
    const { changes, version } = stageMatrix(c, req)
    this.#commit(c, changes, version)
    return { operation_id: version, status: 'completed' }
  }
  #write(key: string, op: Operation) {
    return this.batchUpdate(key, { operations: [op] })[0]
  }
  upsert(key: string, req: Upsert) {
    return this.#write(key, { upsert: req })
  }
  delete(key: string, req: Selector) {
    return this.#write(key, { delete: req })
  }
  setPayload(key: string, req: SetPayload) {
    return this.#write(key, { set_payload: req })
  }
  overwritePayload(key: string, req: SetPayload) {
    return this.#write(key, { overwrite_payload: req })
  }
  deletePayload(key: string, req: DeletePayload) {
    return this.#write(key, { delete_payload: req })
  }
  clearPayload(key: string, req: Selector) {
    return this.#write(key, { clear_payload: req })
  }
  updateVectors(key: string, req: UpdateVectors) {
    return this.#write(key, { update_vectors: req })
  }
  deleteVectors(key: string, req: DeleteVectors) {
    return this.#write(key, { delete_vectors: req })
  }

  getPoint(key: string, id: PointId, options: Projection = {}) {
    const c = this.#get(key)
    c.limits.retrieve(1)
    return projector(c.config, options, true, true)(c.points.get(pointId(id)) ?? missing(id))
  }
  retrieve(key: string, req: { ids: PointId[] } & Projection) {
    const c = this.#get(key)
    check(Array.isArray(req.ids), 'Expected a list of IDs')
    c.limits.retrieve(req.ids.length)
    const project = projector(c.config, req, true)
    const result = []
    for (const id of new Set(req.ids.map(pointId))) {
      const point = c.points.get(id)
      if (point) result.push(project(point))
    }
    return result
  }
  count(key: string, req: { filter?: Filter; exact?: boolean } = {}) {
    const c = this.#get(key)
    c.limits.read(c, req.filter)
    if (!req.filter) return { count: c.points.size }
    let count = 0
    for (const _ of c.matching(req.filter)) count++
    return { count }
  }
  scroll(key: string, req: Scroll = {}) {
    return scroll(this.#get(key), req)
  }
  query(key: string, req: QueryRequest = {}) {
    return query(this.#get(key), req, this.#get)
  }
  queryGroups(key: string, req: GroupRequest) {
    return groups(this.#get(key), req, this.#get)
  }
  /** Search once per row, preserving input order and sharing query options. */
  queryMatrix(key: string, req: MatrixQuery) {
    const c = this.#get(key)
    check(object(req), 'Expected a matrix query')
    const { vectors, ...options } = req
    const matrix = matrixRows(c.config, req.using ?? '', vectors)
    c.limits.batch(matrix.count)
    const row: number[] = []
    const results = []
    for (let i = 0; i < matrix.count; i++) {
      results.push(query(c, { ...options, query: matrix.row(i, row) }, this.#get))
    }
    return results
  }
  queryBatch(key: string, req: QueryBatch) {
    const c = this.#get(key)
    check(
      Array.isArray(req.searches) && ['fail_batch', 'fail_query'].includes(req.on_error ?? 'fail_batch'),
      'Invalid query batch',
    )
    c.limits.batch(req.searches.length)
    return req.searches.map((search) => {
      try {
        return query(c, search, this.#get)
      } catch (error) {
        if (req.on_error !== 'fail_query' || !(error instanceof QdrantError) || error.pointId == null)
          throw error
        return {
          points: [],
          error: {
            code: 'point_not_found',
            message: error.message.replace(/^Not found: /, ''),
            point_id: error.pointId,
          },
        }
      }
    })
  }
  search(key: string, req: SearchRequest) {
    return this.query(key, searchRequest(req)).points
  }
  recommend(key: string, req: Recommendation & QueryRequest) {
    return this.query(key, { ...req, query: { recommend: req } }).points
  }
  facet(key: string, req: FacetRequest) {
    return facet(this.#get(key), req)
  }
  searchMatrixOffsets(key: string, req: MatrixRequest = {}) {
    return matrix(this.#get(key), req)
  }
  searchMatrixPairs(key: string, req: MatrixRequest = {}) {
    const { ids, offsets_row, offsets_col, scores } = this.searchMatrixOffsets(key, req)
    return { pairs: scores.map((score, i) => ({ a: ids[offsets_row[i]], b: ids[offsets_col[i]], score })) }
  }

  #scope(key?: string) {
    this.#ready()
    return key == null ? '' : (this.#aliases.get(key) ?? key)
  }
  exportSnapshot(key?: string): Buffer {
    this.#ready()
    return key == null ? pack(this.#catalog.values(), this.#aliases) : pack([this.#get(key)])
  }
  createSnapshot(key?: string) {
    return this.#snapshots.create(this.#scope(key), this.exportSnapshot(key))
  }
  listSnapshots(key?: string) {
    return this.#snapshots.list(this.#scope(key))
  }
  readSnapshot(snapshot: string, key?: string): Buffer {
    return this.#snapshots.read(this.#scope(key), snapshot)
  }
  deleteSnapshot(snapshot: string, key?: string) {
    return this.#snapshots.delete(this.#scope(key), snapshot)
  }
  restoreSnapshot(
    data: Uint8Array,
    options: { collection?: string; checksum?: string; overwrite?: boolean } = {},
  ) {
    this.#ready()
    if (options.checksum != null) check(checksum(data) === options.checksum, 'Snapshot checksum mismatch')
    const key = options.collection
    const { catalog, aliases } = unpack(data, key)
    if (key != null) {
      check(!this.#aliases.has(key), 'Cannot restore over an alias')
      check(!this.#catalog.has(key) || options.overwrite, 'Collection already exists')
      const c = catalog.get(key)!
      this.#disk?.write(c.def, undefined, c.points.values())
      this.#catalog.set(key, c)
    } else {
      check(!this.#catalog.size || options.overwrite, 'Restore requires an empty database or overwrite')
      this.#disk?.restore(catalog, aliases)
      this.#catalog = catalog
      this.#aliases = aliases
    }
    return true
  }
}

export function openDatabase(options: DatabaseOptions = {}) {
  return new QdrantDatabase(options)
}
