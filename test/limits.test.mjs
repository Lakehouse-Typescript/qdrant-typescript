import test from 'node:test'
import assert from 'node:assert/strict'
import { openDatabase } from 'qdrant-typescript'
import { startServer } from 'qdrant-typescript/server'

function fixture(t, strict) {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('items', {
    vectors: { size: 2, distance: 'Dot' },
    strict_mode_config: { enabled: true, ...strict },
  })
  return db
}
test('tenant restrictions apply to top-level reads and inherited prefetches', (t) => {
  const db = fixture(t, { require_tenant_filter: true })
  db.createPayloadIndex('items', { field_name: 'tenant', field_schema: { type: 'keyword', is_tenant: true } })
  db.upsert('items', {
    points: [
      { id: 1, vector: [1, 0], payload: { tenant: 'one' } },
      { id: 2, vector: [0, 1], payload: { tenant: 'two' } },
    ],
  })
  const rule = { key: 'tenant', match: { value: 'one' } }
  assert.throws(() => db.count('items'), /tenants/)
  assert.throws(() => db.scroll('items', { filter: { should: rule } }), /tenants/)
  assert.throws(() => db.facet('items', { key: 'tenant' }), /tenants/)
  const result = db.query('items', {
    query: { fusion: 'rrf' },
    prefetch: [{ query: [0, 1] }],
    filter: { must: rule },
  })
  assert.deepEqual(
    result.points.map((p) => p.id),
    [1],
  )
})
test('write quotas and failed batches keep earlier values and index counts', (t) => {
  const db = fixture(t, { max_points_count: 2, upsert_max_batchsize: 2, max_payload_index_count: 1 })
  db.createPayloadIndex('items', { field_name: 'k', field_schema: 'keyword' })
  assert.throws(() => db.createPayloadIndex('items', { field_name: 'k2', field_schema: 'keyword' }))
  const points = [1, 2, 3].map((id) => ({ id, vector: [id, 2], payload: { k: 'before' } }))
  db.upsert('items', { points: points.slice(0, 1) })
  assert.throws(() => db.upsert('items', { points }), /batch/)
  assert.throws(
    () =>
      db.batchUpdate('items', {
        operations: [
          { set_payload: { points: [1], payload: { k: 'after' } } },
          { upsert: { points: points.slice(1) } },
        ],
      }),
    /points count/,
  )
  assert.deepEqual(db.facet('items', { key: 'k' }).hits, [{ value: 'before', count: 1 }])
})
test('strict search limits apply to probes, grouping and request batches', (t) => {
  const db = fixture(t, {
    max_query_limit: 12,
    search_max_batchsize: 1,
    search_max_hnsw_ef: 24,
    search_allow_exact: false,
  })
  assert.throws(() => db.query('items', { query: [1, 2], params: { exact: true } }))
  assert.throws(() => db.query('items', { query: [1, 2], params: { hnsw_ef: 25 } }))
  assert.throws(() => db.queryGroups('items', { group_by: 'color', limit: 5, group_size: 3 }))
  assert.throws(() => db.queryBatch('items', { searches: [{}, {}] }))
  db.updateCollection('items', { strict_mode_config: { enabled: false } })
  assert.deepEqual(db.query('items', { limit: 99 }).points, [])
})
test('rate limiting reports retry time and keeps reads separate from writes', async (t) => {
  const database = fixture(t, { read_rate_limit: 1, write_rate_limit: 1 })
  const server = await startServer({ database, port: 0 })
  try {
    database.upsert('items', { points: [{ id: 1, vector: [1, 2] }] })
    assert.equal(database.count('items').count, 1)
    const response = await fetch(server.url + '/collections/items/points/count', {
      method: 'POST',
      body: '{}',
    })
    assert.equal(response.status, 429)
    assert.ok(Number(response.headers.get('retry-after')) > 0)
    assert.throws(() => database.delete('items', { points: [1] }), { status: 429 })
  } finally {
    await server.close()
  }
})
test('uint8 cosine keeps stored bytes and normalizes both sides when scoring', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('bytes', { vectors: { size: 2, distance: 'Cosine', datatype: 'uint8' } })
  db.upsert('bytes', {
    points: [
      { id: 1, vector: [3.9, 4] },
      { id: 2, vector: [100, 1] },
      { id: 3, vector: [1, 0] },
    ],
  })
  const hits = db.query('bytes', { query: [3, 4], with_vector: true }).points
  assert.deepEqual(
    hits.map((p) => p.score),
    [1, 0.6079696, 0.6],
  )
  assert.deepEqual(hits[0].vector, [3, 4])
  assert.deepEqual(
    db.query('bytes', { query: [0.5, 0.5] }).points.map((p) => p.score),
    [0, 0, 0],
  )
})
