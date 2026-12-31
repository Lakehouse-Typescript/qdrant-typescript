import assert from 'node:assert/strict'
import { openDatabase } from 'qdrant-typescript'

// 65537 is coprime to 100000, so each timestamp occurs once in shuffled ID order.
const count = 100_000
const base = 1798550000000000000n
const timestamp = (id) => base + BigInt((id * 65537) % count)
const db = openDatabase()
try {
  db.createCollection('events')
  const points = Array.from({ length: count }, (_, id) => ({
    id,
    vector: {},
    payload: { ns: timestamp(id) },
  }))
  db.upsert('events', { points })
  db.createPayloadIndex('events', { field_name: 'ns', field_schema: 'integer' })
  const page = (i) => {
    const direction = i % 2 ? 'desc' : 'asc'
    const start_from = base + BigInt(1000 + ((i * 3203) % 98000))
    const request = { order_by: { key: 'ns', direction, start_from }, limit: 20, with_payload: false }
    const start = performance.now()
    const { points } = db.scroll('events', request)
    const elapsed = performance.now() - start
    assert.equal(points.length, request.limit)
    for (const [j, point] of points.entries()) {
      const expected = start_from + BigInt(direction === 'asc' ? j : -j)
      assert.equal(point.order_value, expected)
      assert.equal(timestamp(point.id), expected)
    }
    return elapsed
  }
  const cold = page(0)
  const times = []
  for (let i = 0; i < 60; i++) {
    const ms = page(i)
    if (i >= 10) {
      times.push(ms)
    }
  }
  times.sort((a, b) => a - b)
  console.log(`100,000 timestamps, 20 per page. First read ${cold.toFixed(3)} ms.`)
  console.log(`50 warm reads. p50 ${times[25].toFixed(3)} ms, p95 ${times[47].toFixed(3)} ms.`)
} finally {
  db.close()
}
