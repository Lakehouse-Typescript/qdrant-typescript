import test from 'node:test'
import assert from 'node:assert/strict'
import { openDatabase } from 'qdrant-typescript'

test('ordered integer pages skip unindexed values in scroll, query and reranking', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('events')
  const ns = 1798550000000000000n
  const values = [1.5, 2, Number(ns), ns, ns + 1n, String(ns), [2, 2, ns + 1n]]
  db.upsert('events', { points: values.map((n, id) => ({ id, vector: {}, payload: { n } })) })
  db.createPayloadIndex('events', { field_name: 'n', field_schema: 'integer' })
  const order_by = { key: 'n', start_from: 0.5 }
  const pairs = ({ points }) => points.map((p) => [p.id, p.order_value])
  const expected = [
    [1, 2],
    [6, 2],
    [3, ns],
    [4, ns + 1n],
    [6, ns + 1n],
  ]
  assert.deepEqual(pairs(db.scroll('events', { order_by })), expected)
  const query = { order_by }
  assert.deepEqual(pairs(db.query('events', { query, offset: 1, limit: 3 })), expected.slice(1, 4))
  const prefetch = { filter: { must: { has_id: [0, 1, 2, 3] } } }
  assert.deepEqual(pairs(db.query('events', { query, prefetch })), [
    [1, 2],
    [3, ns],
  ])
})

test('ordered queries apply selective and inherited filters before counting the page limit', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('events', {
    strict_mode_config: { enabled: true, unindexed_filtering_retrieve: false },
  })
  db.createPayloadIndex('events', { field_name: 'n', field_schema: { type: 'integer', lookup: false } })
  db.createPayloadIndex('events', { field_name: 'tier', field_schema: 'integer' })
  const points = Array.from({ length: 100 }, (_, id) => ({
    id,
    vector: {},
    payload: { n: 99 - id, tier: id % 20 },
  }))
  db.upsert('events', { points })
  const order_by = { key: 'n', start_from: 5n }
  const filter = { must: { key: 'tier', match: { value: 3 } } }
  const ids = ({ points }) => points.map((p) => p.id)
  assert.deepEqual(ids(db.scroll('events', { order_by, limit: 2, filter })), [83, 63])
  const prefetch = { query: { order_by }, limit: 2 }
  assert.deepEqual(ids(db.query('events', { prefetch, query: { fusion: 'rrf' }, filter })), [83, 63])
  const invalid = { must: { key: 'missing', match: { value: true } } }
  assert.throws(() => db.scroll('events', { order_by, filter: invalid }), /Index required/)
})

test('ordered pages seek in both directions and pick up key and membership changes', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('events')
  db.createPayloadIndex('events', { field_name: 'price', field_schema: 'float' })
  const add = (id, price, active = true) =>
    db.upsert('events', { points: [{ id, vector: {}, payload: { price, active } }] })
  add(4, 1.25)
  add(3, 5.5)
  add(1, 5.5)
  add(2, 8, false)
  const page = (direction, start_from) =>
    db
      .scroll('events', {
        order_by: { key: 'price', direction, start_from },
        filter: { must: { key: 'active', match: { value: true } } },
        limit: 2,
      })
      .points.map((p) => p.id)
  assert.deepEqual(page('asc', 2), [1, 3])
  assert.deepEqual(page('desc'), [1, 3])
  assert.deepEqual(page('desc', 5.5), [1, 3])
  assert.deepEqual(page('desc', 5), [4])
  assert.deepEqual(page('asc', 9), [])
  assert.deepEqual(page('desc', 1), [])
  add(0, 5.5)
  assert.deepEqual(page('asc', 5.5), [0, 1])
  db.setPayload('events', { points: [4], payload: { price: 6.25 } })
  assert.deepEqual(page('desc'), [4, 0])
  db.delete('events', { points: [4, 0] })
  assert.deepEqual(page('desc'), [1, 3])
  db.setPayload('events', { points: [2], payload: { active: true } })
  assert.deepEqual(page('desc'), [2, 1])
})

for (const [distance, datatype = 'float32'] of [
  ['Cosine'],
  ['Euclid'],
  ['Manhattan'],
  ['Dot'],
  ['Cosine', 'uint8'],
  ['Cosine', 'float16'],
]) {
  test(distance + ' ' + datatype + ' HNSW recall, exact override and buffered writes', (t) => {
    const db = openDatabase()
    t.after(() => db.close())
    let seed = 1984
    const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32
    const vector = () =>
      Array.from({ length: 12 }, () => (datatype === 'uint8' ? Math.floor(random() * 256) : random() * 2 - 1))
    db.createCollection('images', {
      vectors: { size: 12, distance, datatype },
      hnsw_config: { m: 12, ef_construct: 64 },
    })
    db.upsert('images', { points: Array.from({ length: 650 }, (_, id) => ({ id, vector: vector() })) })
    const params = { hnsw_ef: 80 }
    const queries = Array.from({ length: 16 }, vector)
    const before = queries.map((query) => db.query('images', { query, limit: 10 }).points)
    assert.equal(db.getCollection('images').indexed_vectors_count, 0)
    assert.equal(db.buildVectorIndex('images'), 650)
    let overlap = 0
    for (const [index, query] of queries.entries()) {
      const items = db.query('images', { query, params }).points
      const expected = before[index]
      assert.deepEqual(db.query('images', { query, params: { ...params, exact: true } }).points, expected)
      assert.equal(items.length, 10)
      overlap += items.filter((item) =>
        expected.some((x) => x.id === item.id && x.score === item.score),
      ).length
    }
    assert.ok(overlap >= 152, 'Recall@10 was ' + overlap + '/160')
    db.setPayload('images', { points: [5], payload: { flag: true } })
    assert.equal(db.getCollection('images').indexed_vectors_count, 650)
    assert.equal(
      db.query('images', {
        params,
        query: vector(),
        filter: { must: { key: 'flag', match: { value: true } } },
      }).points[0].id,
      5,
    )
    db.delete('images', { points: [5] })
    assert.equal(db.getCollection('images').indexed_vectors_count, 649)
    db.query('images', { query: vector(), params })
    assert.equal(db.getCollection('images').indexed_vectors_count, 649)
    db.updateVectors('images', { points: [{ id: 3, vector: vector() }] })
    assert.equal(db.getCollection('images').indexed_vectors_count, 648)
  })
}

test('search sees replacements, inserts and field deletion throughout a graph refresh', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  const field = { size: 2, distance: 'Euclid' }
  db.createCollection('docs', { vectors: { a: field, b: field } })
  const point = (id) => ({ id, vector: { a: [id, 1], b: [id, 2] } })
  db.upsert('docs', { points: Array.from({ length: 400 }, (_, id) => point(id)) })
  db.buildVectorIndex('docs', 'a')
  db.buildVectorIndex('docs', 'b')
  const count = () => db.getCollection('docs').indexed_vectors_count
  const search = (x, using = 'a') =>
    db.query('docs', { using, query: [x, 1], limit: 4, params: { hnsw_ef: 48 } }).points
  const move = (id, x) => db.updateVectors('docs', { points: [{ id, vector: { a: [x, 1] } }] })
  move(0, 500)
  move(0, 600)
  assert.equal(count(), 799)
  assert.equal(search(600)[0].id, 0)
  assert.equal(search(0)[0].id, 1)
  db.deleteVectors('docs', { points: [1], vector: ['a'] })
  assert.equal(search(1)[0].id, 2)
  assert.equal(search(1, 'b')[0].id, 1)
  db.upsert('docs', { points: [point(700)] })
  assert.equal(search(700)[0].id, 700)
  db.delete('docs', { points: [700] })
  assert.equal(search(700)[0].id, 0)
  assert.equal(count(), 798)

  for (let id = 2; id < 75; id++) move(id, 1000 + id)
  assert.equal(search(1015)[0].id, 15)
  assert.equal(count(), 725)
  // Change an early row, a late row and a new row after the rebuild starts.
  move(0, -1000)
  move(390, 2000)
  db.delete('docs', { points: [397] })
  db.upsert('docs', { points: [point(3000)] })
  for (let i = 0; i < 410; i++) {
    assert.equal(search(-1000)[0].id, 0)
    assert.equal(search(2000)[0].id, 390)
    assert.equal(search(3000)[0].id, 3000)
    assert.ok(search(397).every((hit) => hit.id !== 397))
    if (count() > 725) break
  }
  assert.equal(count(), 795) // a has 396 current graph entries and b has 399.
  assert.equal(db.buildVectorIndex('docs', 'a'), 399)
  assert.equal(count(), 798)
  assert.equal(search(-1000)[0].id, 0)
})

test('filtered graph search crosses nonmatching vertices and sees current payloads and vectors', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('docs', { vectors: { size: 2, distance: 'Euclid' } })
  db.createPayloadIndex('docs', { field_name: 'public', field_schema: 'bool' })
  const point = (id) => ({ id, vector: [id, 0], payload: { public: id % 3 !== 0, group: id % 7 } })
  db.upsert('docs', { points: Array.from({ length: 900 }, (_, id) => point(id)) })
  const filter = {
    must: { key: 'public', match: { value: true } },
    must_not: { key: 'group', match: { value: 5 } },
  }
  const params = { hnsw_ef: 48, filtered_hnsw: true }
  const search = (x, options = params, queryFilter = filter) =>
    db.query('docs', {
      query: [x, 0],
      filter: queryFilter,
      params: options,
      limit: 10,
      offset: 1,
      with_payload: true,
    }).points
  const count = () => db.getCollection('docs').indexed_vectors_count
  const exact = { ...params, exact: true }
  assert.deepEqual(search(333.1, { hnsw_ef: 48 }), search(333.1, exact))
  assert.equal(count(), 0)
  assert.throws(() => search(1, { ...params, filtered_hnsw: 1 }), /filtered_hnsw/)
  const small = { must: { has_id: [8, 20, 202, 800] } }
  assert.deepEqual(search(202, params, small), search(202, exact, small))
  assert.equal(count(), 0)
  for (const x of [7.1, 333.1, 742.3, 892.6]) assert.deepEqual(search(x), search(x, exact))
  assert.equal(count(), 900)
  db.setPayload('docs', { points: [332, 334, 335], payload: { public: false } })
  db.updateVectors('docs', { points: [{ id: 1, vector: [333.7, 0] }] })
  db.delete('docs', { points: [337] })
  db.upsert('docs', { points: [{ ...point(902), vector: [333.5, 0] }] })
  const hits = search(333.1)
  assert.deepEqual(hits, search(333.1, exact))
  assert.ok(hits.some((p) => p.id === 1))
  assert.ok(hits.every((p) => p.payload.public && p.payload.group !== 5 && p.id !== 337))
  // Sparse matches on an unindexed field cause an exact retry.
  const selective = { must: { key: 'group', match: { value: 6 } } }
  assert.deepEqual(search(30.4, params, selective), search(30.4, exact, selective))
})

test('filtered HNSW has high recall on a seeded, broad filter', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  let seed = 123
  const vector = () =>
    Array.from({ length: 16 }, () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32 - 0.5)
  db.createCollection('docs', { vectors: { size: 16, distance: 'Cosine' } })
  db.upsert('docs', {
    points: Array.from({ length: 1000 }, (_, id) => ({ id, vector: vector(), payload: { tenant: id % 5 } })),
  })
  let overlap = 0
  for (let i = 0; i < 20; i++) {
    const request = {
      query: vector(),
      limit: 10,
      filter: { must_not: { key: 'tenant', match: { value: i % 5 } } },
    }
    const expected = db.query('docs', request).points
    const found = db.query('docs', { ...request, params: { filtered_hnsw: true, hnsw_ef: 64 } }).points
    assert.equal(found.length, 10)
    assert.ok(found.every((p) => p.id % 5 !== i % 5))
    overlap += found.filter((p) => expected.some((e) => e.id === p.id && e.score === p.score)).length
  }
  assert.ok(overlap >= 190, 'Filtered recall@10 was ' + overlap + '/200')
})
