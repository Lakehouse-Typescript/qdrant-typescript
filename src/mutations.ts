import { vectorReader } from './vector-columns.js'
import type { Collection } from './collection.js'
import { check, missing, object, payload, pointId, strings, validate, type StoredPoint } from './core.js'
import { mutateAt, path } from './paths.js'
import { matrixRows } from './matrix.js'
import { metric, prepareMatrixRow, prepareVectors } from './vectors.js'
import type { MatrixUpsert, Operation, Point, PointId, Selector, UpdateResult, Upsert } from './types.js'

function rows(input: Upsert): Point[] {
  const { points, batch } = input
  check((points != null) !== (batch != null), 'Provide either points or batch')
  if (batch == null) {
    check(Array.isArray(points) && points.length, 'Expected a non-empty list of points')
    return points
  }
  const { ids, vectors, payloads } = batch
  check(Array.isArray(ids) && ids.length, 'Expected a non-empty list of IDs')
  check(
    payloads == null || (Array.isArray(payloads) && payloads.length === ids.length),
    'Payloads and IDs must have the same length',
  )
  check(Array.isArray(vectors) || object(vectors), 'Expected batch vectors')
  const read = vectorReader(vectors, ids.length)
  return ids.map((id, i) => ({ id, vector: read(i), payload: payloads?.[i] }))
}

export type Changes = Map<PointId, StoredPoint | undefined>

// Changes stay private until the entire request has validated and the disk transaction has committed.
class WriteBatch {
  readonly changes: Changes = new Map()
  readonly collection: Collection
  version: number
  constructor(collection: Collection) {
    this.collection = collection
    this.version = collection.def.version
  }
  get(id: PointId) {
    return this.changes.has(id) ? this.changes.get(id) : this.collection.points.get(id)
  }
  *all() {
    for (const [id, p] of this.collection.points) if (!this.changes.has(id)) yield p
    for (const p of this.changes.values()) if (p) yield p
  }
  *select(selector: Selector, allowMissing = false) {
    const { points, filter } = selector
    check(
      (points != null || filter != null) && (points == null || Array.isArray(points)),
      'Expected points or a filter',
    )
    const matches = this.collection.filter(filter, true)
    if (points != null) {
      for (const id of new Set(points.map(pointId))) {
        const p = this.get(id)
        if (!p) {
          if (allowMissing) continue
          missing(id)
        }
        if (matches(p)) yield p
      }
    } else {
      // Capture membership once so a write cannot select its own new values.
      for (const p of [...this.all()]) if (matches(p)) yield p
    }
  }
  upserter(input: Pick<Upsert, 'update_mode' | 'update_filter'>) {
    const mode = input.update_mode ?? 'upsert'
    check(['upsert', 'insert_only', 'update_only'].includes(mode), 'Unknown update mode')
    const matches = this.collection.filter(input.update_filter, true)
    return (id: PointId, vectors: StoredPoint['vectors'], data: StoredPoint['payload']) => {
      const old = this.get(id)
      if (old ? mode === 'insert_only' || !matches(old) : mode === 'update_only') return
      this.changes.set(id, { id, vectors, payload: data, version: this.version })
    }
  }
  upsert(input: Upsert) {
    const put = this.upserter(input)
    for (const [index, row] of rows(input).entries()) {
      check(Boolean(object(row)), 'Expected a point')
      const id = pointId(row.id)
      const vectors = prepareVectors(this.collection.config, row.vector, index)
      put(id, vectors, payload(row.payload ?? {}))
    }
  }
  apply(op: Operation): UpdateResult {
    check(
      Boolean(object(op)) && Object.keys(op).length === 1 && object(Object.values(op)[0]),
      'Expected one update operation',
    )
    const version = ++this.version
    if ('upsert' in op) this.upsert(op.upsert)
    else if ('delete' in op) {
      for (const p of this.select(op.delete, true)) this.changes.set(p.id, undefined)
    } else if ('update_vectors' in op) {
      const { points } = op.update_vectors
      check(Array.isArray(points) && points.length, 'Expected points to update')
      const matches = this.collection.filter(op.update_vectors.update_filter, true)
      for (const [index, row] of points.entries()) {
        const id = pointId(row?.id)
        const old = this.get(id) ?? missing(id)
        const updates = prepareVectors(this.collection.config, row.vector, index)
        validate(
          Object.keys(updates).length,
          'points[' + index + '].vector: must specify vectors to update for point',
        )
        if (!matches(old)) continue
        const vectors = { ...old.vectors, ...updates }
        this.changes.set(id, { ...old, vectors, version })
      }
    } else if ('delete_vectors' in op) {
      const { vector } = op.delete_vectors
      strings(vector, 'Vector names')
      check(vector.length, 'Expected vector names')
      for (const key of vector) metric(this.collection.config, key)
      for (const p of this.select(op.delete_vectors)) {
        const vectors = { ...p.vectors }
        for (const key of vector) delete vectors[key]
        this.changes.set(p.id, { ...p, vectors, version })
      }
    } else if ('set_payload' in op || 'overwrite_payload' in op) {
      const overwrite = 'overwrite_payload' in op
      const body = overwrite ? op.overwrite_payload : op.set_payload
      const parts = body.key == null ? undefined : path(body.key)
      const patch = payload(body.payload, parts?.length)
      for (const p of this.select(body)) {
        const data = parts ? structuredClone(p.payload) : { ...(overwrite ? {} : p.payload), ...patch }
        if (parts) mutateAt(data, parts, patch, overwrite)
        this.changes.set(p.id, { ...p, payload: data, version })
      }
    } else if ('clear_payload' in op) {
      for (const p of this.select(op.clear_payload)) this.changes.set(p.id, { ...p, payload: {}, version })
    } else if ('delete_payload' in op) {
      const { keys } = op.delete_payload
      strings(keys, 'Payload keys')
      const paths = keys.map(path)
      for (const p of this.select(op.delete_payload)) {
        const data = structuredClone(p.payload)
        for (const parts of paths) mutateAt(data, parts)
        this.changes.set(p.id, { ...p, payload: data, version })
      }
    } else check(false, 'Unknown update operation')
    return { operation_id: version, status: 'completed' }
  }
}
export function stageMatrix(collection: Collection, input: MatrixUpsert) {
  const { ids, vectors, payloads, using = '' } = input
  check(Array.isArray(ids) && ids.length, 'Expected a non-empty list of IDs')
  check(
    payloads == null || (Array.isArray(payloads) && payloads.length === ids.length),
    'Payloads and IDs must have the same length',
  )
  const matrix = matrixRows(collection.config, using, vectors)
  check(matrix.count === ids.length, 'Vectors and IDs must have the same length')
  const batch = new WriteBatch(collection)
  const version = ++batch.version
  const put = batch.upserter(input)
  for (let i = 0; i < matrix.count; i++) {
    const id = pointId(ids[i])
    const row = prepareMatrixRow(matrix.row(i), matrix.params)
    put(id, { [using]: row }, payload(payloads?.[i] ?? {}))
  }
  collection.limits.matrixWrite(collection, matrix.count, batch.changes)
  return { changes: batch.changes, version }
}

export function stage(collection: Collection, operations: Operation[]) {
  check(Array.isArray(operations) && operations.length, 'Expected a non-empty list of operations')
  const batch = new WriteBatch(collection)
  const results = operations.map((op) => batch.apply(op))
  collection.limits.writes(collection, operations, batch.changes)
  return { changes: batch.changes, results, version: batch.version }
}
