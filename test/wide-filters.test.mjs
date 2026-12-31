import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { openDatabase } from 'qdrant-typescript'
import { startServer } from 'qdrant-typescript/server'

const adjacent = 9007199254740993n
const min = -(1n << 63n)
const max = (1n << 64n) - 1n

test('integer predicates agree before and after indexing and reopening a packed collection', (t) => {
  const path = mkdtempSync(join(tmpdir(), 'qdrant-integers-'))
  let db = openDatabase({ path })
  t.after(() => {
    db.close()
    rmSync(path, { recursive: true, force: true })
  })
  const values = [min, -adjacent, -1n, 0, 1n, adjacent - 1n, adjacent, max, String(adjacent), null]
  const payloads = values.map((value) => ({ value, nested: { values: [value] } }))
  db.createCollection('quotes', { vectors: { size: 2, distance: 'Cosine' } })
  db.upsertMatrix('quotes', {
    ids: values.map((_, i) => i),
    vectors: { data: new Float32Array(values.length * 2).fill(1), shape: [values.length, 2] },
    payloads,
  })
  assert.equal(payloads[2].value, -1n)
  function verify() {
    const select = (condition, key = 'value') =>
      db
        .query('quotes', {
          query: [1, 1],
          params: { exact: true },
          filter: { must: { key, ...condition } },
        })
        .points.map((p) => p.id)
    assert.deepEqual(select({ match: { value: adjacent } }), [6])
    assert.deepEqual(select({ match: { value: 1 } }), [4])
    assert.deepEqual(select({ match: { value: 1n } }), [4])
    assert.deepEqual(select({ match: { value: -1n } }, 'nested.values'), [2])
    assert.deepEqual(select({ match: { any: [min, 0n, max] } }), [0, 3, 7])
    assert.deepEqual(select({ match: { except: [min, 1, adjacent, max] } }), [1, 2, 3, 5, 8])
    assert.deepEqual(select({ range: { gte: 0 } }), [3, 4, 5, 6, 7])
    assert.deepEqual(select({ range: { gt: adjacent - 1n, lt: max } }), [6])
    assert.deepEqual(select({ range: { gte: min, lte: -0.5 } }), [0, 1, 2])
    assert.deepEqual(select({ match: { value: String(adjacent) } }), [8])
    assert.throws(() => select({ match: { value: Number(adjacent) } }), /Invalid match/)
    assert.throws(() => select({ match: { any: [max + 1n] } }), /Invalid match/)
    assert.throws(() => select({ range: { lt: min - 1n } }), /Invalid range/)
    assert.throws(() => select({ values_count: { gt: max } }), /Invalid range/)
  }
  function verifyIndex() {
    verify()
    const expected = [min, -adjacent, -1, 0, 1, adjacent - 1n, adjacent, max]
    assert.equal(db.getCollection('quotes').payload_schema.value.points, expected.length)
    assert.deepEqual(
      db.facet('quotes', { key: 'value' }).hits,
      expected.map((value) => ({ value, count: 1 })),
    )
    const page = db.scroll('quotes', { order_by: 'value' })
    assert.deepEqual(
      page.points.map((p) => p.order_value),
      expected,
    )
    const order_by = { key: 'value', direction: 'desc', start_from: adjacent }
    const result = db.query('quotes', { query: { order_by }, limit: 3 })
    assert.deepEqual(
      result.points.map((p) => p.order_value),
      [adjacent, adjacent - 1n, 1],
    )
  }
  verify()
  db.createPayloadIndex('quotes', { field_name: 'value', field_schema: 'integer' })
  verifyIndex()
  db.close()
  db = openDatabase({ path })
  verifyIndex()
})

test('integer facets and ordered pages track duplicate values, replacements and deletes', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('events')
  db.createPayloadIndex('events', { field_name: 'at', field_schema: 'integer' })
  db.upsert('events', {
    points: [
      { id: 3, vector: {}, payload: { at: [adjacent, adjacent, max] } },
      { id: 2, vector: {}, payload: { at: adjacent } },
      { id: 1, vector: {}, payload: { at: adjacent - 1n } },
    ],
  })
  const order_by = { key: 'at', start_from: adjacent }
  const page = () => db.scroll('events', { order_by }).points.map((p) => [p.id, p.order_value])
  assert.deepEqual(page(), [
    [2, adjacent],
    [3, adjacent],
    [3, max],
  ])
  assert.deepEqual(db.facet('events', { key: 'at' }).hits, [
    { value: adjacent, count: 2 },
    { value: adjacent - 1n, count: 1 },
    { value: max, count: 1 },
  ])
  db.setPayload('events', { points: [3], payload: { at: max } })
  db.delete('events', { points: [2] })
  assert.deepEqual(page(), [[3, max]])
  assert.deepEqual(db.facet('events', { key: 'at' }).hits, [
    { value: adjacent - 1n, count: 1 },
    { value: max, count: 1 },
  ])
  assert.throws(() => db.scroll('events', { order_by: { key: 'at', start_from: max + 1n } }), /start_from/)
})

test('grouped lookups keep wide integer keys distinct from decimal strings', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('docs')
  db.createCollection('authors')
  const keys = [max, adjacent, adjacent - 1n, String(adjacent), min, max]
  db.upsert('authors', { points: [max, adjacent].map((id) => ({ id, vector: {} })) })
  db.upsert('docs', { points: keys.map((author, id) => ({ id, vector: {}, payload: { author } })) })
  const { groups } = db.queryGroups('docs', { group_by: 'author', with_lookup: 'authors' })
  assert.deepEqual(
    groups.map((g) => g.id),
    keys.slice(0, -1),
  )
  assert.deepEqual(
    groups.map((g) => g.lookup?.id ?? null),
    [max, adjacent, null, null, null],
  )
  assert.deepEqual(
    groups[0].hits.map((p) => p.id),
    [0, 5],
  )
})

test('HTTP ranges and matches distinguish adjacent nanoseconds and preserve exact integer tokens', async (t) => {
  const server = await startServer({ port: 0 })
  t.after(() => server.close())
  const { db, url } = server
  db.createCollection('quotes')
  const points = url + '/collections/quotes/points'
  const send = async (method, suffix, body) => {
    const response = await fetch(points + suffix, { method, body })
    const text = await response.text()
    assert.equal(response.status, 200, text)
    return text
  }
  await send(
    'PUT',
    '',
    `{"points":[
    {"id":0,"vector":{},"payload":{"n": 1798550000000000000}},
    {"id":1,"vector":{},"payload":{"n":1798550000000000001}},
    {"id":2,"vector":{},"payload":{"n":"1798550000000000001"}}
  ]}`,
  )
  db.createPayloadIndex('quotes', { field_name: 'n', field_schema: 'integer' })
  const page = await send('POST', '/scroll', '{"order_by":{"key":"n","start_from":1798550000000000001}}')
  assert.deepEqual(
    JSON.parse(page).result.points.map((p) => p.id),
    [1],
  )
  assert.ok(page.includes('"order_value":1798550000000000001'))
  const grouped = await send('POST', '/query/groups', '{"group_by":"n"}')
  assert.ok(grouped.includes('"id":1798550000000000001'))
  const searches = [
    '"match":{"value":1798550000000000001}',
    '"range":{"gt":\n1798550000000000000 \t,"lte":1798550000000000001}',
    '"match":{"any":[1798550000000000001]}',
  ]
  for (const condition of searches) {
    const text = await send(
      'POST',
      '/query',
      `{"filter":{"must":{"key":"n",${condition}}},"with_payload":true}`,
    )
    assert.deepEqual(
      JSON.parse(text).result.points.map((p) => p.id),
      [1],
    )
    assert.ok(text.includes('"n":1798550000000000001'))
  }
})

test('a full ranking heap keeps lower IDs on equal scores across filters, thresholds and offsets', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  const ids = [max, adjacent, 7, 4, 2, 1, 0]
  for (const distance of ['Cosine', 'Dot', 'Euclid', 'Manhattan']) {
    db.createCollection(distance, { vectors: { size: 2, distance } })
    const points = ids.map((id, i) => ({
      id,
      vector: i === 2 ? [-1, 0] : [1, 0],
      payload: { 'trip.zone': i === 4 ? ['a'] : ['b', 'c'] },
    }))
    db.upsert(distance, { points })
    const req = { query: Float32Array.of(1, 0), limit: 3, offset: 1 }
    const select = (extra) => db.query(distance, { ...req, ...extra }).points.map((p) => p.id)
    assert.deepEqual(select({}), [1, 2, 4])
    const filter = { must: { key: '"trip.zone"', match: { value: 'c' } } }
    assert.deepEqual(select({ filter }), [1, 4, adjacent])
    assert.deepEqual(select({ filter, score_threshold: 0.5 }), [1, 4, adjacent])
    assert.deepEqual(select({ filter, limit: 10, offset: 0 }), [0, 1, 4, adjacent, max, 7])
    assert.deepEqual(select({ filter: { must: { key: 'constructor', match: { except: [0] } } } }), [])
  }
})
