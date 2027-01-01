// Run `npm run demo` from the repository root.

import { openDatabase } from 'qdrant-typescript'

const db = openDatabase()
try {
  db.createCollection('library', {
    vectors: { meaning: { size: 3, distance: 'Cosine' } },
    sparse_vectors: { words: { modifier: 'idf' } },
  })
  const books = [
    ['Trail guide to the Alps', [0.9, 0.2, 0.1], 'travel'],
    ['A short history of climbing', [0.8, 0.3, 0.2], 'history'],
    ['Cooking on a camping stove', [0.3, 0.9, 0.2], 'travel'],
  ]
  const document = (text) => ({ model: 'qdrant/bm25', text })
  db.upsert('library', {
    points: books.map(([title, meaning, topic], index) => ({
      id: index + 1,
      vector: { meaning, words: document(title) },
      payload: { title, topic },
    })),
  })
  db.createPayloadIndex('library', { field_name: 'topic', field_schema: 'keyword' })

  const result = db.query('library', {
    prefetch: [
      { using: 'words', query: document('mountain trail') },
      { using: 'meaning', query: [1, 0.1, 0] },
    ],
    query: { fusion: 'rrf' },
    filter: { must: { key: 'topic', match: { value: 'travel' } } },
    with_payload: ['title'],
  })
  for (const point of result.points) console.log(point.score, point.payload.title)
} finally {
  db.close()
}
