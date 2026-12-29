import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { openDatabase } from 'qdrant-typescript'

const config = { vectors: { size: 2, distance: 'Euclid' } }
const packed = (...values) => ({ data: Float64Array.from(values), shape: [values.length / 2, 2] })

function fixture(t, options = config) {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('gear', options)
  return db
}

test('strided named matrices read each tensor once and keep projected results in query order', (t) => {
  const db = fixture(t, { vectors: { image: config.vectors } })
  const ids = [1, 18446744073709551615n, 3]
  const payloads = ['jacket', 'shoes', 'hat'].map((name) => ({ name, city: 'Berlin' }))
  const data = new Float32Array([99, 99, 1, 2, 3, 4, 5, 6, 99]).subarray(1)
  let reads = 0
  const vectors = {
    get data() {
      reads++
      return data
    },
    shape: [3, 2],
    offset: 1,
    strides: [1, 3],
  }
  db.upsertMatrix('gear', { vectors, ids, payloads, using: 'image' })
  assert.equal(reads, 1)
  assert.deepEqual([...data], [99, 1, 2, 3, 4, 5, 6, 99])
  data.fill(0)
  payloads[1].name = 'changed'
  const options = {
    using: 'image',
    with_payload: ['name'],
    with_vector: true,
    limit: 1,
    filter: { must: { key: 'city', match: { value: 'Berlin' } } },
  }
  const queries = { ...packed(5, 2, 6, 3), offset: 3, strides: [-2, -1] }
  const hits = db.queryMatrix('gear', { ...options, vectors: queries })
  assert.deepEqual(
    hits,
    db.queryBatch('gear', {
      searches: [
        [3, 6],
        [2, 5],
      ].map((query) => ({ ...options, query })),
    }),
  )
  assert.deepEqual(
    hits.map(({ points: [p] }) => [p.id, p.score, p.payload]),
    [
      [3, 0, { name: 'hat' }],
      [ids[1], 0, { name: 'shoes' }],
    ],
  )
  assert.throws(() => db.queryMatrix('gear', { vectors: queries }), /dense vector/)
})

test('matrix writes and reads share dense rounding, normalization and storage with ordinary batches', (t) => {
  const db = fixture(t)
  const ids = [10, 20]
  const rows = [
    [3.01, 4.999],
    [-1, 300],
  ]
  for (const vectors of [
    { size: 2, distance: 'Cosine' },
    { size: 2, distance: 'Dot', datatype: 'float16' },
    { size: 2, distance: 'Cosine', datatype: 'uint8' },
    { size: 2, distance: 'Manhattan', multivector_config: { comparator: 'max_sim' } },
  ]) {
    const name = vectors.datatype ?? vectors.distance
    db.createCollection(name, { vectors })
    db.createCollection(name + '-batch', { vectors })
    const input = packed(...rows.flat())
    const before = input.data.slice()
    const status = db.upsertMatrix(name, { ids, vectors: input })
    assert.deepEqual(status, db.upsert(name + '-batch', { batch: { ids, vectors: rows } }))
    assert.deepEqual(
      db.queryMatrix(name, { vectors: input, with_vector: true }),
      rows.map((query) => db.query(name + '-batch', { query, with_vector: true })),
    )
    assert.deepEqual(input.data, before)
  }
})

test('matrix update modes and filters use the latest staged point', (t) => {
  const db = fixture(t)
  db.upsertMatrix('gear', {
    ids: [1, 1],
    vectors: packed(1, 2, 3, 4),
    payloads: [{ keep: true }, null],
    update_mode: 'insert_only',
  })
  const request = { ids: [1, 2], vectors: packed(3, 4, 5, 6), update_mode: 'update_only' }
  db.upsertMatrix('gear', { ...request, update_filter: { must: { key: 'keep', match: { value: false } } } })
  assert.deepEqual(db.getPoint('gear', 1).vector, [1, 2])
  db.upsertMatrix('gear', { ...request, update_filter: { must: { key: 'keep', match: { value: true } } } })
  assert.deepEqual(db.getPoint('gear', 1).vector, [3, 4])
  assert.equal(db.count('gear').count, 1)
})

test('matrix views validate shape, typed storage, bounds and aligned columns', (t) => {
  const db = fixture(t)
  const vectors = packed(1, 2, 3, 4)
  for (const change of [
    { shape: [4] },
    { shape: [1, 4] },
    { shape: [1.5, 2] },
    { shape: [3, 2] },
    { strides: [1] },
    { strides: [1, 0.5] },
    { strides: [-2, 1] },
    { offset: 1 },
    { offset: -1 },
    { data: [1, 2, 3, 4] },
    { data: new DataView(new ArrayBuffer(8)) },
    { data: new BigInt64Array(4) },
  ]) {
    assert.throws(() => db.queryMatrix('gear', { vectors: { ...vectors, ...change } }), { status: 400 })
  }
  assert.throws(() => db.upsertMatrix('gear', { ids: [1], vectors }), /Vectors and IDs/)
  assert.throws(() => db.upsertMatrix('gear', { ids: [1, 2], vectors, payloads: [] }), /Payloads and IDs/)
  assert.throws(() => db.upsertMatrix('gear', { ids: [], vectors: packed() }), /non-empty/)
  assert.deepEqual(db.queryMatrix('gear', { vectors: packed() }), [])
  assert.equal(db.count('gear').count, 0)
})

test('a failed final row leaves the durable operation, payload index and vectors intact', (t) => {
  const path = mkdtempSync(join(tmpdir(), 'qdrant-matrix-'))
  let db = openDatabase({ path })
  t.after(() => {
    db.close()
    rmSync(path, { recursive: true, force: true })
  })
  db.createCollection('gear', config)
  db.createPayloadIndex('gear', { field_name: 'name', field_schema: 'keyword' })
  const initial = db.upsertMatrix('gear', { ids: [1], vectors: packed(1, 2), payloads: [{ name: 'first' }] })
  for (const value of [NaN, Infinity, 1e40]) {
    const vectors = packed(3, 4, 5, value)
    assert.throws(
      () => db.upsertMatrix('gear', { ids: [1, 2], vectors, payloads: [{ name: 'other' }, null] }),
      { status: 422 },
    )
    assert.throws(() => db.queryMatrix('gear', { vectors }), { status: 422 })
  }
  assert.deepEqual(db.facet('gear', { key: 'name' }).hits, [{ value: 'first', count: 1 }])
  db.close()
  db = openDatabase({ path })
  assert.deepEqual(db.scroll('gear', { with_vector: true }).points, [
    { id: 1, vector: [1, 2], payload: { name: 'first' } },
  ])
  assert.equal(
    db.upsertMatrix('gear', { ids: [2], vectors: packed(0, 1) }).operation_id,
    initial.operation_id + 1,
  )
})

test('strict limits apply to matrix batch sizes, collection capacity and individual queries', (t) => {
  const db = fixture(t, {
    ...config,
    strict_mode_config: {
      enabled: true,
      upsert_max_batchsize: 2,
      search_max_batchsize: 1,
      max_points_count: 1,
      max_query_limit: 2,
    },
  })
  assert.throws(
    () => db.upsertMatrix('gear', { ids: [1, 1, 1], vectors: packed(1, 2, 3, 4, 5, 6) }),
    /batch size/,
  )
  assert.throws(() => db.upsertMatrix('gear', { ids: [1, 2], vectors: packed(1, 2, 3, 4) }), /points count/)
  assert.throws(() => db.queryMatrix('gear', { vectors: packed(1, 2, 3, 4), limit: 1 }), /batch size/)
  assert.throws(() => db.queryMatrix('gear', { vectors: packed(1, 2), limit: 3 }), /limit/)
  assert.equal(db.count('gear').count, 0)
})
