import test from 'node:test'
import assert from 'node:assert/strict'
import { openDatabase } from 'qdrant-typescript'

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
