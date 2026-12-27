import { QdrantClient } from '@qdrant/js-client-rest'
import { startServer } from 'qdrant-typescript/server'

const server = await startServer({ port: 0 })
try {
  const client = new QdrantClient({ url: server.url })
  await client.createCollection('places', { vectors: { size: 2, distance: 'Cosine' } })
  await client.upsert('places', {
    wait: true,
    points: [
      { id: 1, vector: [1, 0], payload: { name: 'Museum' } },
      { id: 2, vector: [0, 1], payload: { name: 'Park' } },
    ],
  })
  const result = await client.query('places', { query: [1, 0.1], with_payload: true, limit: 1 })
  console.log(result.points[0])
} finally {
  await server.close()
}
