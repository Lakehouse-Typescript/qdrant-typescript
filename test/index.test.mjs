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
  test(distance + ' ' + datatype + ' HNSW recall, exact override and index invalidation', (t) => {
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
    assert.equal(db.getCollection('images').indexed_vectors_count, 0)
    db.query('images', { query: vector(), params })
    assert.equal(db.getCollection('images').indexed_vectors_count, 649)
    db.updateVectors('images', { points: [{ id: 3, vector: vector() }] })
    assert.equal(db.getCollection('images').indexed_vectors_count, 0)
  })
}
