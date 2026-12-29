import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { openDatabase } from 'qdrant-typescript'

const config = { size: 2, distance: 'Cosine' }
const ids = [9007199254740993n, 18446744073709551615n, 9007199254740995n]
const snapshotId = '9223372036854775807'
const packed = () => ({
  rows: 3,
  dimensions: 2,
  data: new Float32Array([NaN, 3, 4, 0, 2, 3, 4, NaN]).subarray(1, 7),
})
const payloads = ids.map((id, index) => ({ index, snapshotId, source: id.toString() }))

test('packed embeddings preserve exact identities and row positions after a durable round trip', (t) => {
  const path = mkdtempSync(join(tmpdir(), 'qdrant-packed-'))
  let db = openDatabase({ path })
  t.after(() => {
    db.close()
    rmSync(path, { recursive: true, force: true })
  })
  db.createCollection('docs', { vectors: config })
  const matrix = packed()
  db.upsert('docs', { batch: { ids, vectors: matrix, payloads } })
  assert.deepEqual(Array.from(matrix.data), [3, 4, 0, 2, 3, 4])
  matrix.data.fill(NaN)
  db.close()
  db = openDatabase({ path })
  const query = Float32Array.of(NaN, 3, 4, NaN).subarray(1, 3)
  const filter = { must: { key: 'snapshotId', match: { value: snapshotId } } }
  const results = db.query('docs', { query, filter, with_payload: true, with_vector: true })
  assert.deepEqual(
    results.points.map((p) => p.id),
    [ids[0], ids[2], ids[1]],
  )
  assert.deepEqual(
    results.points.map((p) => p.payload),
    [payloads[0], payloads[2], payloads[1]],
  )
  assert.equal(results.points[0].score, 1)
  assert.deepEqual(results.points[0].vector, [0.6, 0.8])
  assert.deepEqual(
    results.points,
    db.search('docs', { vector: query, with_payload: true, with_vector: true }),
  )
  assert.deepEqual(query, Float32Array.of(3, 4))
})

test('typed and packed named columns mix with legacy vectors and preserve literal column names', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('docs', { vectors: { data: config, rows: config, dimensions: config } })
  const matrix = packed()
  const vectors = {
    data: matrix,
    rows: [Float32Array.of(3, 4), Float32Array.of(0, 2), Float32Array.of(3, 4)],
    dimensions: [
      [3, 4],
      [0, 2],
      [3, 4],
    ],
  }
  db.upsert('docs', { batch: { ids, vectors, payloads } })
  const query = Float32Array.of(0, 1)
  const hits = db.queryBatch('docs', {
    searches: ['data', 'rows', 'dimensions'].map((using) => ({ using, query: { nearest: query }, limit: 1 })),
  })
  for (const hit of hits) assert.equal(hit.points[0].id, ids[1])
  assert.deepEqual(db.search('docs', { vector: { name: 'rows', vector: query }, limit: 1 }), hits[0].points)
})

test('standard typed point, batch, query, prefetch and update calls share precision rules', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  const vectors = packed().data
  const rows = ids.map((_, i) => vectors.subarray(2 * i, 2 * i + 2))
  for (const v of [
    config,
    { ...config, datatype: 'float16' },
    { ...config, datatype: 'uint8' },
    { ...config, distance: 'Manhattan', multivector_config: { comparator: 'max_sim' } },
  ]) {
    const name = v.datatype ?? v.distance
    const ref = name + '-ref'
    for (const key of [name, ref]) db.createCollection(key, { vectors: v })
    db.upsert(name, { batch: { ids, vectors: rows } })
    db.upsert(ref, { batch: { ids, vectors: rows.map((row) => Array.from(row)) } })
    const vector = Float32Array.from([1.013, 5000])
    db.upsert(name, { points: [{ id: 19, vector }] })
    db.upsert(ref, { points: [{ id: 19, vector: Array.from(vector) }] })
    db.updateVectors(name, { points: [{ id: ids[1], vector }] })
    db.updateVectors(ref, { points: [{ id: ids[1], vector: Array.from(vector) }] })
    const options = (query) => ({ query, prefetch: { query, limit: 4 }, with_vector: true })
    assert.deepEqual(db.query(name, options(vector)), db.query(ref, options(Array.from(vector))))
  }
})

test('invalid layouts, nonfinite tails and strict limits leave the previous batch intact', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('docs', {
    vectors: config,
    strict_mode_config: { enabled: true, upsert_max_batchsize: 3 },
  })
  const upsert = (vectors, keys = ids) => db.upsert('docs', { batch: { ids: keys, vectors } })
  const matrix = packed()
  const previous = upsert(matrix)
  for (const change of [
    { rows: 2 },
    { dimensions: 3 },
    { dimensions: 0 },
    { dimensions: 1.5 },
    { data: new Float64Array(6) },
    { data: new Float32Array(7) },
    { data: new Float32Array(5) },
  ]) {
    assert.throws(() => upsert({ ...matrix, ...change }), { status: 400 })
  }
  matrix.data.fill(0)
  matrix.data[5] = Infinity
  assert.throws(() => upsert(matrix), /finite/)
  assert.throws(
    () => upsert({ data: new Float32Array(8), rows: 4, dimensions: 2 }, [...ids, 4]),
    /batch size/,
  )
  assert.deepEqual(db.getPoint('docs', ids[0]).vector, [0.6, 0.8])
  assert.equal(upsert(packed()).operation_id, previous.operation_id + 1)
})
