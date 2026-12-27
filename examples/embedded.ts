import { openDatabase, type Point, type QueryRequest } from 'qdrant-typescript'

const db = openDatabase()
try {
  db.createCollection('places', { vectors: { size: 2, distance: 'Cosine' } })
  const points: Point[] = [
    { id: 1, vector: [1, 0], payload: { name: 'Museum', city: 'Berlin' } },
    { id: 2, vector: [0, 1], payload: { name: 'Park', city: 'Paris' } },
  ]
  db.upsert('places', { points })
  const request: QueryRequest = {
    query: [0.9, 0.1],
    filter: { must: { key: 'city', match: { value: 'Berlin' } } },
    with_payload: ['name'],
    limit: 1,
  }
  const [nearest] = db.query('places', request).points
  console.log(nearest.payload?.name, nearest.score)
} finally {
  db.close()
}
