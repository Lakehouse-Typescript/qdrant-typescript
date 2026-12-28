import { openDatabase } from 'qdrant-typescript'
import assert from 'node:assert/strict'

const count = Number(process.env.POINTS ?? 10000)
const size = Number(process.env.DIMENSIONS ?? 128)
assert.ok(Number.isSafeInteger(count) && count > 0 && Number.isSafeInteger(size) && size > 0)
let seed = 43
const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32
const vector = () => Array.from({ length: size }, () => random() * 2 - 1)
const db = openDatabase()
db.createCollection('bench', { vectors: { size, distance: 'Cosine' }, sparse_vectors: { terms: {} } })
db.createPayloadIndex('bench', { field_name: 'tenant', field_schema: 'integer' })
let insertMs = 0
for (let start = 0; start < count; start += 500) {
  const points = Array.from({ length: Math.min(500, count - start) }, (_, i) => {
    const id = start + i
    return {
      id,
      vector: {
        '': vector(),
        terms: { indices: [id % 100, 100 + (id % 500)], values: [random(), random()] },
      },
      payload: { tenant: id % 100 },
    }
  })
  const now = performance.now()
  db.upsert('bench', { points })
  insertMs += performance.now() - now
}
console.log(
  count + ' points × ' + size + ' dimensions, ' + Math.round((count * 1000) / insertMs) + ' points written/s',
)
const queries = Array.from({ length: 120 }, vector)
function measure(label, fn) {
  const durations = []
  for (let i = 0; i < queries.length; i++) {
    const start = performance.now()
    const result = fn(queries[i], i)
    const elapsed = performance.now() - start
    assert.ok(result.points.length <= 10)
    if (i >= 20) durations.push(elapsed)
  }
  durations.sort((a, b) => a - b)
  console.log(label + ' p50 ' + durations[49].toFixed(3) + ' ms, p95 ' + durations[94].toFixed(3) + ' ms')
}
measure('Exact top 10', (query) => db.query('bench', { query }))
measure('Indexed 1% filter', (query, i) =>
  db.query('bench', { query, filter: { must: { key: 'tenant', match: { value: i % 100 } } } }),
)
measure('Sparse top 10', (_, i) =>
  db.query('bench', { using: 'terms', query: { indices: [i % 100], values: [1] } }),
)
let offset = null,
  seen = 0
const start = performance.now()
do {
  const page = db.scroll('bench', { limit: 100, offset, with_payload: false })
  seen += page.points.length
  offset = page.next_page_offset
} while (offset !== null)
assert.equal(seen, count)
console.log('Scroll in pages of 100: ' + (performance.now() - start).toFixed(2) + ' ms')
if (process.env.HNSW === '1') {
  const start = performance.now()
  db.buildVectorIndex('bench')
  console.log('Graph build ' + ((performance.now() - start) / 1000).toFixed(2) + ' s')
  const widths = (process.env.HNSW_EF ?? '96,256,384').split(',').map(Number)
  for (const hnsw_ef of widths) {
    const params = { hnsw_ef }
    console.log('hnsw_ef = ' + hnsw_ef)
    measure('HNSW top 10', (query) => db.query('bench', { query, params }))
    let total = 0,
      matched = 0
    for (const query of queries.slice(20)) {
      const exact = new Set(db.query('bench', { query }).points.map((p) => p.id))
      const approx = db.query('bench', { query, params }).points
      total += exact.size
      matched += approx.filter((p) => exact.has(p.id)).length
    }
    console.log('Recall@10 ' + ((100 * matched) / total).toFixed(1) + '%')
    const filter = { must_not: { key: 'tenant', match: { any: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] } } }
    const filtered = { hnsw_ef, filtered_hnsw: true }
    measure('Filtered exact', (query) => db.query('bench', { query, filter }))
    measure('Filtered HNSW', (query) => db.query('bench', { query, filter, params: filtered }))
    let hits = 0,
      possible = 0
    for (const query of queries.slice(20)) {
      const exact = new Set(db.query('bench', { query, filter }).points.map((p) => p.id))
      const approx = db.query('bench', { query, filter, params: filtered }).points
      possible += exact.size
      hits += approx.filter((p) => exact.has(p.id)).length
      assert.ok(approx.every((p) => Number(p.id) % 100 >= 10))
    }
    if (possible) console.log('Filtered recall@10 ' + ((100 * hits) / possible).toFixed(1) + '%')
  }
  if (process.env.MIXED === '1') {
    const params = { hnsw_ef: widths[0] }
    console.log('Mixed writes, hnsw_ef = ' + params.hnsw_ef)
    const times = []
    let matches = 0,
      size = 0
    for (const [i, query] of queries.entries()) {
      db.updateVectors('bench', { points: [{ id: i % count, vector: { '': vector() } }] })
      const start = performance.now()
      const hits = db.query('bench', { query, params }).points
      const ms = performance.now() - start
      if (i < 20) continue
      times.push(ms)
      const expected = new Set(db.query('bench', { query, params: { exact: true } }).points.map((p) => p.id))
      matches += hits.filter((hit) => expected.has(hit.id)).length
      size += expected.size
    }
    times.sort((a, b) => a - b)
    console.log(
      'First query after update p50 ' +
        times[49].toFixed(3) +
        ' ms, p95 ' +
        times[94].toFixed(3) +
        ' ms, recall@10 ' +
        ((100 * matches) / size).toFixed(1) +
        '%',
    )
  }
}
db.close()
