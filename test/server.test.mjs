import assert from 'node:assert/strict'
import test from 'node:test'
import { QdrantClient } from '@qdrant/js-client-rest'
import { openDatabase } from 'qdrant-typescript'
import { startServer, apiVersion } from 'qdrant-typescript/server'

const collection = 'books'
const schema = { vectors: { title: { size: 2, distance: 'Dot' } }, sparse_vectors: { words: {} } }
async function serve(t, options = {}) {
  const errors = []
  const server = await startServer({ port: 0, onError: (e) => errors.push(e), ...options })
  t.after(async () => {
    await server.close()
    assert.deepEqual(errors, [])
  })
  return server
}

test('official REST client writes, aliases, named vectors, filtering, facets and lifecycle', async (t) => {
  const server = await serve(t)
  const client = new QdrantClient({ url: server.url })
  assert.equal((await client.versionInfo()).version, apiVersion)
  assert.equal(await client.createCollection(collection, schema), true)
  assert.deepEqual(await client.collectionExists(collection), { exists: true })
  await client.updateCollectionAliases({
    actions: [{ create_alias: { collection_name: collection, alias_name: 'live' } }],
  })
  assert.equal((await client.getCollectionAliases('books')).aliases[0].alias_name, 'live')
  const update = await client.upsert('live', {
    batch: {
      ids: [11, 12, 13],
      vectors: {
        title: [
          [1, 0],
          [0, 1],
          [0.5, 0.5],
        ],
        words: [
          { indices: [1], values: [1] },
          { indices: [2], values: [1] },
          { indices: [2], values: [2] },
        ],
      },
      payloads: [{ genre: 'news' }, { genre: 'fiction' }, { genre: 'news' }],
    },
  })
  assert.equal(update.status, 'completed')
  await client.createPayloadIndex(collection, { field_name: 'genre', field_schema: 'keyword', wait: true })
  const filter = { must: [{ key: 'genre', match: { value: 'news' } }] }
  assert.equal((await client.count(collection, { filter })).count, 2)
  assert.deepEqual((await client.facet(collection, { key: 'genre' })).hits, [
    { value: 'news', count: 2 },
    { value: 'fiction', count: 1 },
  ])
  const req = { using: 'title', query: [1, 0], filter, limit: 2 }
  assert.deepEqual(
    (await client.query(collection, req)).points.map((p) => p.id),
    [11, 13],
  )
  const batch = await client.queryBatch(collection, {
    searches: [req, { using: 'words', query: { indices: [2], values: [1] } }],
  })
  assert.deepEqual(
    batch[1].points.map((p) => p.id),
    [13, 12],
  )
  const groups = await client.queryGroups(collection, {
    using: 'title',
    query: [1, 0],
    group_by: 'genre',
    group_size: 1,
  })
  assert.deepEqual(
    groups.groups.map((g) => g.hits[0].id),
    [11, 12],
  )
  const page = await client.scroll(collection, { limit: 1, with_vector: ['title'] })
  assert.equal(page.next_page_offset, 12)
  assert.deepEqual(page.points[0].vector, { title: [1, 0] })
  await client.batchUpdate(collection, {
    operations: [{ set_payload: { points: [12], payload: { genre: 'news' } } }, { delete: { points: [13] } }],
  })
  await client.updateVectors(collection, { points: [{ id: 12, vector: { title: [4, 1] } }] })
  assert.equal((await client.query(collection, req)).points[0].id, 12)
  await client.deleteVectors(collection, { points: [12], vector: ['title'] })
  assert.deepEqual(
    (await client.query(collection, req)).points.map((p) => p.id),
    [11],
  )
  assert.equal((await client.getCollection(collection)).points_count, 2)
  await client.deleteCollection(collection)
  assert.deepEqual(await client.getCollections(), { collections: [] })
})

test('API key, health probes, malformed requests and size limit', async (t) => {
  const server = await serve(t, { apiKey: 'local-test', maxBodyBytes: 128 })
  const url = server.url + '/collections/demo'
  assert.equal((await fetch(server.url + '/readyz')).status, 200)
  assert.equal((await fetch(url)).status, 403)
  const headers = { 'api-key': 'local-test' }
  assert.equal((await fetch(url, { method: 'PUT', headers, body: '{}' })).status, 200)
  const auth = { authorization: 'Bearer local-test' }
  assert.equal((await fetch(url, { headers: auth })).status, 200)
  for (const [body, status] of [
    ['{', 400],
    ['[]', 400],
    ['x'.repeat(400), 413],
  ]) {
    const response = await fetch(url + '/points', { method: 'PUT', body, headers })
    assert.equal(response.status, status)
    assert.equal(typeof (await response.json()).status.error, 'string')
  }
  assert.equal((await fetch(url + '/points/1', { headers })).status, 404)
  assert.equal(
    (await fetch(url + '/points/query', { method: 'POST', headers, body: '{"limit":0}' })).status,
    422,
  )
  assert.equal((await fetch(url + '/points/query', { method: 'POST', headers, body: '{}' })).status, 200)
})

test('raw JSON uint64 values are exact through writes, reads and deletes', async (t) => {
  const { url, db } = await serve(t)
  db.createCollection(collection)
  const points = url + '/collections/books/points'
  const id = '18446744073709551615'
  const response = await fetch(points, {
    method: 'PUT',
    body: '{"points":[{"id":' + id + ',"vector":{},"payload":{"count":' + id + '}}]}',
  })
  assert.equal(response.status, 200)
  assert.equal((await response.json()).result.status, 'acknowledged')
  const record = await (await fetch(points + '/' + id)).text()
  assert.ok(record.includes('"id":' + id))
  assert.ok(record.includes('"count":' + id))
  assert.equal(
    (await fetch(points + '/delete', { method: 'POST', body: '{"points":[' + id + ']}' })).status,
    200,
  )
  assert.equal(db.count(collection).count, 0)
})

test('official client snapshots, binary download, multipart upload and local recovery', async (t) => {
  const { url, db } = await serve(t)
  const client = new QdrantClient({ url })
  db.createCollection(collection)
  db.upsert(collection, { points: [{ id: 1, vector: {}, payload: { k: 42 } }] })
  const info = await client.createSnapshot(collection)
  assert.deepEqual(await client.listSnapshots(collection), [info])
  const file = await fetch(url + '/collections/books/snapshots/' + info.name)
  assert.equal(file.headers.get('content-type'), 'application/octet-stream')
  const blob = await file.blob()
  assert.equal(blob.size, info.size)
  const form = new FormData()
  form.set('snapshot', blob, info.name)
  const copy = await fetch(url + '/collections/copy/snapshots/upload?checksum=' + info.checksum, {
    method: 'POST',
    body: form,
  })
  assert.equal(copy.status, 200)
  assert.equal(db.getPoint('copy', 1).payload.k, 42)
  db.delete(collection, { points: [1] })
  await client.recoverSnapshot(collection, { location: info.name, checksum: info.checksum })
  assert.equal(db.count(collection).count, 1)
  await client.deleteSnapshot(collection, info.name)
  assert.deepEqual(await client.listSnapshots(collection), [])
})

test('concurrent client requests share one database with the embedded API', async (t) => {
  const database = openDatabase()
  const server = await serve(t, { database })
  database.createCollection(collection)
  const client = new QdrantClient({ url: server.url })
  await Promise.all(
    Array.from({ length: 32 }, (_, id) => client.upsert(collection, { points: [{ id, vector: {} }] })),
  )
  assert.equal(database.count(collection).count, 32)
  await server.close()
  assert.equal(database.closed, false)
  database.close()
})

test('standalone service metadata, collection settings and legacy search routes', async (t) => {
  const { url, db } = await serve(t)
  const base = url + '/collections/docs'
  db.createCollection('docs', { vectors: { size: 2, distance: 'Dot' } })
  db.upsert('docs', {
    points: [
      { id: 1, vector: [1, 0] },
      { id: 2, vector: [0, 1] },
    ],
  })
  const client = new QdrantClient({ url })
  await client.updateCollection('docs', { rescoring_strategy: 'by_segment' })
  await client.updateCollection('docs', { params: { read_fan_out_factor: 1 } })
  const config = (await client.getCollection('docs')).config
  assert.equal(config.rescoring_strategy, 'by_segment')
  assert.equal(config.params.read_fan_out_factor, 1)
  const cluster = await client.collectionClusterInfo('docs')
  assert.equal(cluster.local_shards[0].points_count, 2)
  const optimizations = await (await fetch(base + '/optimizations?with=idle_segments')).json()
  assert.equal(optimizations.result.idle_segments[0].points_count, 2)
  assert.match(await (await fetch(url + '/metrics')).text(), /qdrant_typescript_collections 1/)
  assert.equal((await fetch(url + '/cluster/recover', { method: 'POST' })).status, 405)
  async function post(route, body) {
    const response = await fetch(base + '/points/' + route, { method: 'POST', body: JSON.stringify(body) })
    assert.equal(response.status, 200)
    return (await response.json()).result
  }
  assert.equal((await post('search', { vector: [1, 0], limit: 1 }))[0].id, 1)
  assert.equal((await post('recommend', { positive: [2], limit: 1 }))[0].id, 1)
  assert.equal((await post('search/batch', { searches: [{ vector: [0, 1], limit: 1 }] }))[0][0].id, 2)
  assert.equal((await post('discover', { target: 1, context: [], limit: 1 }))[0].id, 2)
  await client.setPayload('docs', { points: [1], payload: { title: 'New' } })
  await client.overwritePayload('docs', { points: [1], payload: { tag: 'news' } })
  assert.deepEqual((await client.retrieve('docs', { ids: [1] }))[0].payload, { tag: 'news' })
  await client.deletePayload('docs', { points: [1], keys: ['tag'] })
  await client.clearPayload('docs', { points: [1] })
  assert.deepEqual(db.getPoint('docs', 1).payload, {})
})
