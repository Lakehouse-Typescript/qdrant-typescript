import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { QdrantClient } from '@qdrant/js-client-rest'
import { startServer } from 'qdrant-typescript/server'

const reference = new URL(process.env.QDRANT_URL ?? 'http://127.0.0.1:6333')
assert.ok(
  ['localhost', '127.0.0.1', '[::1]'].includes(reference.hostname),
  'Use a local Qdrant reference server',
)
const local = await startServer({ port: 0 })
// Reference collection creation can pause requests to the in-memory service during disk sync.
local.server.keepAliveTimeout = 60_000
const clients = [reference.href, local.url].map((url) => new QdrantClient({ url, checkCompatibility: false }))
const referenceCollections = []
let referenceVersion
let seed = 192793
const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32
function vector(size) {
  return Array.from({ length: size }, () => random() * 2 - 1)
}
const points = Array.from({ length: 384 }, (_, id) => ({
  id,
  vector: vector(24),
  payload: { bucket: id % 7, price: id % 43 },
}))
let compared = 0
function compare(expected, actual, context) {
  assert.deepEqual(
    actual.map((x) => x.id),
    expected.map((x) => x.id),
    context,
  )
  for (const [i, hit] of expected.entries()) {
    const value = actual[i].score
    assert.ok(
      Math.abs(value - hit.score) < 2e-5 * Math.max(1, Math.abs(hit.score)),
      context + ' for point ' + hit.id + ': ' + value + ' vs ' + hit.score,
    )
  }
  compared++
}
async function create(config, points) {
  const name = 'reference_' + randomUUID()
  for (const client of clients) {
    await client.createCollection(name, config)
    if (client === clients[0]) referenceCollections.push(name)
    await client.upsert(name, { points, wait: true })
  }
  return name
}
async function compareSearches(name, searches, label) {
  const [expected, actual] = await Promise.all(clients.map((client) => client.queryBatch(name, { searches })))
  assert.equal(actual.length, searches.length)
  for (const [i, req] of searches.entries())
    compare(expected[i].points, actual[i].points, label + ' ' + JSON.stringify(req))
}
try {
  referenceVersion = (await clients[0].versionInfo()).version
  for (const distance of ['Dot', 'Cosine', 'Euclid', 'Manhattan']) {
    const name = await create({ vectors: { size: 24, distance } }, points)
    for (let batch = 0; batch < 4; batch++) {
      const searches = Array.from({ length: 20 }, (_, i) => ({
        query: i % 5 ? vector(24) : Math.floor(random() * points.length),
        limit: 1 + Math.floor(random() * 20),
        offset: Math.floor(random() * 5),
        params: { exact: true },
        filter:
          i % 2
            ? {
                must: [
                  { key: 'bucket', match: { value: i % 7 } },
                  { key: 'price', range: { lt: 38 } },
                ],
              }
            : undefined,
      }))
      await compareSearches(name, searches, distance)
    }
  }

  const config = { vectors: { v: { size: 24, distance: 'Dot' } }, sparse_vectors: { s: { modifier: 'idf' } } }
  const text = ['cats', 'foxes', 'hello world', 'the quick brown fox jumps over the lazy dog', 'a']
  const doc = (text) => ({ model: 'qdrant/bm25', text })
  const name = await create(
    config,
    text.map((s, id) => ({ id, vector: { v: points[id].vector, s: doc(s) } })),
  )
  const prefetch = [
    { query: vector(24), using: 'v', limit: 5 },
    { query: doc('fox'), using: 's', limit: 5 },
  ]
  await compareSearches(
    name,
    [
      { query: doc('cat'), using: 's' },
      { query: doc('fox'), using: 's' },
      { query: doc('hello world'), using: 's' },
      { query: { fusion: 'dbsf' }, prefetch },
      { query: { rrf: { k: 7, weights: [1, 1.3] } }, prefetch },
      { query: { recommend: { positive: [0, 1], negative: [2] } }, using: 'v' },
      { query: { recommend: { positive: [1], negative: [3], strategy: 'best_score' } }, using: 'v' },
      {
        query: {
          relevance_feedback: {
            target: vector(24),
            feedback: [
              { example: 1, score: 1 },
              { example: 2, score: 0.3 },
            ],
            strategy: { naive: { a: 1, b: 0.5, c: 0.5 } },
          },
        },
        using: 'v',
      },
    ],
    'hybrid',
  )
} finally {
  // Closing the in-memory database drops all local collections together.
  const results = await Promise.allSettled([
    local.close(),
    ...referenceCollections.map((name) => clients[0].deleteCollection(name)),
  ])
  const errors = results.filter((r) => r.status === 'rejected').map((r) => r.reason)
  if (errors.length) throw new AggregateError(errors, 'Reference cleanup failed')
}
console.log(compared + ' matching rankings and score sets against Qdrant ' + referenceVersion)
