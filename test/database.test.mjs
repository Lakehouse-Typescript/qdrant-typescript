import test from 'node:test'
import assert from 'node:assert/strict'
import { openDatabase, QdrantError } from 'qdrant-typescript'

function collection(t, config = { vectors: { distance: 'Dot', size: 2 } }) {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('docs', config)
  return db
}
function ids(result) {
  return result.points.map((p) => p.id)
}
function closeTo(actual, expected, tolerance = 1e-5) {
  assert.ok(Math.abs(actual - expected) < tolerance, actual + ' is not near ' + expected)
}

for (const [distance, expected] of [
  ['Dot', [10, 5, 0]],
  ['Cosine', [1, 1, 0]],
  ['Euclid', [0, Math.sqrt(5), Math.sqrt(5)]],
  ['Manhattan', [0, 3, 3]],
]) {
  test(distance + ' search, strict score threshold and offset', (t) => {
    const db = collection(t, { vectors: { distance, size: 2 } })
    db.upsert('docs', {
      batch: {
        ids: [1, 2, 3],
        vectors: [
          [1, 2],
          [2, 4],
          [0, 0],
        ],
      },
    })
    const query = [1, 2]
    const result = db.query('docs', { query })
    result.points.forEach((hit, i) => closeTo(hit.score, expected[i]))
    assert.deepEqual(db.query('docs', { query, offset: 1, limit: 1 }).points, result.points.slice(1, 2))
    const better = db.query('docs', {
      query,
      score_threshold: distance === 'Dot' ? 5 : distance === 'Cosine' ? 0 : 1,
    })
    assert.equal(better.points.length, distance === 'Cosine' ? 2 : 1)
    assert.deepEqual(db.search('docs', { vector: query }), result.points)
  })
}

test('score thresholds compare strict bounds at float32 precision', (t) => {
  const db = collection(t)
  db.upsert('docs', {
    points: [
      { id: 1, vector: [0.1, 0] },
      { id: 2, vector: [0.10000001, 0] },
    ],
  })
  assert.deepEqual(ids(db.query('docs', { query: [1, 0], score_threshold: 0.1 })), [2])
})

test('dense fields named indices and values retain their independent shapes', (t) => {
  const db = collection(t, {
    vectors: { indices: { distance: 'Dot', size: 2 }, values: { distance: 'Dot', size: 1 } },
  })
  const vector = { indices: [0, 1], values: [9] }
  db.upsert('docs', { points: [{ id: 1, vector }] })
  assert.deepEqual(db.getPoint('docs', 1).vector, vector)
  assert.equal(db.query('docs', { query: [2], using: 'values' }).points[0].score, 18)
})

test('bounded ranking matches an independent full sort across ties and filters', (t) => {
  const db = collection(t)
  const points = Array.from({ length: 1027 }, (_, id) => ({
    id,
    vector: [id % 17, id % 23],
    payload: { group: id % 4 },
  })).reverse()
  db.upsert('docs', { points })
  const filter = { must: { key: 'group', match: { value: 2 } } }
  const expected = points
    .filter((p) => p.payload.group === 2)
    .sort((a, b) => b.vector[0] - a.vector[0] || a.id - b.id)
    .map((p) => p.id)
  const options = { query: [1, 0], filter, offset: 19, limit: 89 }
  assert.deepEqual(ids(db.query('docs', options)), expected.slice(19, 108))
  db.createPayloadIndex('docs', { field_name: 'group', field_schema: 'integer' })
  assert.deepEqual(ids(db.query('docs', options)), expected.slice(19, 108))
})

test('normalized storage, point references, batch errors and immutable read results', (t) => {
  const db = collection(t, { vectors: { distance: 'Cosine', size: 2 } })
  const data = { id: 1, vector: [3, 4], payload: { chapters: [{ title: 'One' }] } }
  db.upsert('docs', { points: [data, { id: 2, vector: [0, 1] }] })
  data.payload.chapters[0].title = 'edited'
  const record = db.getPoint('docs', 1)
  assert.deepEqual(record.vector, [0.6, 0.8])
  assert.equal(record.payload.chapters[0].title, 'One')
  record.vector[0] = 42
  record.payload.chapters.pop()
  assert.equal(db.getPoint('docs', 1).payload.chapters.length, 1)
  assert.equal(db.query('docs', { query: 1 }).points[0].score, 0.8)
  const batch = db.queryBatch('docs', { searches: [{ query: 1 }, { query: 404 }], on_error: 'fail_query' })
  assert.deepEqual(ids(batch[0]), [2])
  assert.equal(batch[1].error.code, 'point_not_found')
  assert.throws(() => db.queryBatch('docs', { searches: [{ query: 404 }] }), { status: 404 })
})

test('ordered mixed IDs, inclusive scroll cursor and canonical UUIDs', (t) => {
  const db = collection(t)
  const uuid = 'f47ac10b-58cc-4372-a567-0e02b2c3d479'
  const big = 18446744073709551615n
  db.upsert('docs', { points: [uuid.toUpperCase(), big, 3, 0].map((id) => ({ id, vector: [0, 1] })) })
  const page = db.scroll('docs', { limit: 2 })
  assert.deepEqual(ids(page), [0, 3])
  assert.equal(page.next_page_offset, big)
  assert.deepEqual(ids(db.scroll('docs', { offset: page.next_page_offset })), [big, uuid])
  assert.equal(db.getPoint('docs', uuid.replaceAll('-', '')).id, uuid)
  for (const id of [-1, 1.01, '2', big + 1n, Number.MAX_SAFE_INTEGER + 1])
    assert.throws(() => db.getPoint('docs', id), QdrantError)
})

test('batch changes are ordered, atomic and reflected in live indexes', (t) => {
  const db = collection(t)
  db.createPayloadIndex('docs', { field_name: 'color', field_schema: 'keyword' })
  const insert = { upsert: { points: [{ id: 1, vector: [1, 2], payload: { color: 'red' } }] } }
  const set = {
    set_payload: { payload: { color: 'blue' }, filter: { must: { key: 'color', match: { value: 'red' } } } },
  }
  assert.throws(
    () =>
      db.batchUpdate('docs', {
        operations: [insert, set, { update_vectors: { points: [{ id: 2, vector: [1, 1] }] } }],
      }),
    { status: 404 },
  )
  assert.equal(db.count('docs').count, 0)
  assert.deepEqual(db.facet('docs', { key: 'color' }).hits, [])
  const results = db.batchUpdate('docs', { operations: [insert, set] })
  assert.equal(results[1].operation_id, results[0].operation_id + 1)
  assert.deepEqual(db.facet('docs', { key: 'color' }).hits, [{ value: 'blue', count: 1 }])
  db.updateVectors('docs', {
    points: [{ id: 1, vector: [3, 4] }],
    update_filter: { must: { key: 'color', match: { value: 'red' } } },
  })
  assert.deepEqual(db.getPoint('docs', 1).vector, [1, 2])
  db.delete('docs', { filter: { must: { key: 'color', match: { value: 'blue' } } } })
  assert.deepEqual(db.facet('docs', { key: 'color' }).hits, [])
})

test('failed writes leave the collection unchanged, including insert and update modes', (t) => {
  const db = collection(t)
  db.upsert('docs', { points: [{ id: 1, vector: [1, 1] }] })
  const before = db.getPoint('docs', 1)
  for (const vector of [[1], [NaN, 2], [1, Infinity], [1e50, 2], { unknown: [1, 2] }]) {
    assert.throws(
      () =>
        db.upsert('docs', {
          points: [
            { id: 1, vector: [0, 1] },
            { id: 2, vector },
          ],
        }),
      QdrantError,
    )
    assert.deepEqual(db.getPoint('docs', 1), before)
  }
  assert.throws(() => db.delete('docs', {}), QdrantError)
  assert.throws(() => db.delete('docs', { filter: { must: { key: 'x' } } }), QdrantError)
  db.upsert('docs', { points: [{ id: 1, vector: [2, 1] }], update_mode: 'insert_only' })
  db.upsert('docs', { points: [{ id: 2, vector: [0, 1] }], update_mode: 'update_only' })
  assert.deepEqual(db.getPoint('docs', 1), before)
  assert.equal(db.count('docs').count, 1)
})

test('nested filtering binds conditions to a single array element', (t) => {
  const db = collection(t)
  db.upsert('docs', {
    points: [
      {
        id: 1,
        vector: [0, 1],
        payload: {
          offers: [
            { price: 20, shop: 'A' },
            { price: 1, shop: 'B' },
          ],
        },
      },
      { id: 2, vector: [1, 0], payload: { offers: [{ price: 5, shop: 'A' }] } },
    ],
  })
  const filter = {
    must: {
      nested: {
        key: 'offers',
        filter: {
          must: [
            { key: 'shop', match: { value: 'A' } },
            { key: 'price', range: { lt: 10 } },
          ],
        },
      },
    },
  }
  assert.deepEqual(ids(db.scroll('docs', { filter })), [2])
  db.setPayload('docs', { filter, key: 'offers[].meta', payload: { active: true } })
  assert.deepEqual(db.getPoint('docs', 2, { with_payload: ['offers[].meta'] }).payload, {
    offers: [{ meta: { active: true } }],
  })
  db.deletePayload('docs', { points: [2], keys: ['offers[].meta.active'] })
  assert.deepEqual(db.getPoint('docs', 2).payload.offers[0].meta, {})
  db.createPayloadIndex('docs', {
    field_name: 'offers[].price',
    field_schema: { type: 'integer', nested: 'offers' },
  })
  assert.deepEqual(ids(db.scroll('docs', { order_by: 'offers[].price' })), [1, 2, 1])
})

test('filter logic handles missing values, dates and geo shapes with holes', (t) => {
  const db = collection(t)
  db.upsert('docs', {
    points: [
      {
        id: 1,
        vector: [1, 2],
        payload: { tags: ['a', 'b'], when: '2025-02-15T00:00:00Z', place: { lon: 1, lat: 1 } },
      },
      { id: 2, vector: [0, 0], payload: { tags: null, place: { lon: 3, lat: 3 } } },
      { id: 3, vector: [1, 2] },
    ],
  })
  const find = (must) => ids(db.scroll('docs', { filter: { must } }))
  assert.deepEqual(find({ is_null: { key: 'tags' } }), [2])
  assert.deepEqual(find({ is_empty: { key: 'tags' } }), [2, 3])
  assert.deepEqual(find({ key: 'tags', values_count: { lt: 1 } }), [2, 3])
  assert.deepEqual(find({ key: 'when', range: { gte: '2025-02-14', lt: '2025-02-16' } }), [1])
  const square = (a, b) => ({
    points: [
      [a, a],
      [a, b],
      [b, b],
      [b, a],
      [a, a],
    ].map(([lon, lat]) => ({ lon, lat })),
  })
  assert.deepEqual(
    find({ key: 'place', geo_polygon: { exterior: square(0, 4), interiors: [square(2, 4)] } }),
    [1],
  )
  const conditions = [
    { has_id: [1, 2] },
    { key: 'place', geo_radius: { center: { lon: 1, lat: 1 }, radius: 300 } },
  ]
  assert.deepEqual(ids(db.scroll('docs', { filter: { min_should: { conditions, min_count: 2 } } })), [1])
})

test('aliases are switched as a single transaction', (t) => {
  const db = collection(t)
  db.createCollection('next')
  const create = (collection_name) => ({ create_alias: { alias_name: 'live', collection_name } })
  const remove = { delete_alias: { alias_name: 'live' } }
  db.updateCollectionAliases({ actions: [create('docs')] })
  assert.throws(() => db.updateCollectionAliases({ actions: [remove, create('missing')] }), { status: 404 })
  assert.equal(db.getAliases().aliases[0].collection_name, 'docs')
  db.updateCollectionAliases({ actions: [remove, create('next')] })
  db.upsert('live', { points: [{ id: 1, vector: {} }] })
  assert.equal(db.count('next').count, 1)
  db.deleteCollection('next')
  assert.equal(db.collectionExists('live').exists, false)
})

test('scroll resumes after insertions, deletions, payload changes and absent cursor IDs', (t) => {
  const db = collection(t)
  const points = [9, 1, 3, 5, 7].map((id) => ({ id, vector: [1, 1], payload: { flag: true } }))
  db.upsert('docs', { points })
  const filter = { must: { key: 'flag', match: { value: true } } }
  const first = db.scroll('docs', { filter, limit: 2 })
  assert.deepEqual(ids(first), [1, 3])
  db.delete('docs', { points: [5] })
  db.upsert('docs', { points: [{ id: 6, vector: [1, 1], payload: { flag: true } }] })
  db.setPayload('docs', { points: [7], payload: { flag: false } })
  const rest = db.scroll('docs', { filter, offset: first.next_page_offset, limit: 2 })
  assert.deepEqual(ids(rest), [6, 9])
  assert.equal(rest.next_page_offset, null)
  assert.equal(db.scroll('docs', { offset: 10 }).points.length, 0)
})
