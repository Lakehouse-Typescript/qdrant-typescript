import { openDatabase } from 'qdrant-typescript'
import { startServer, type ServerOptions } from 'qdrant-typescript/server'

const database = openDatabase()
try {
  database.createCollection('places', { vectors: { size: 2, distance: 'Cosine' } })
  database.upsert('places', { points: [{ id: 1, vector: [1, 0], payload: { name: 'Museum' } }] })

  const options: ServerOptions = { database, port: 0 }
  const service = await startServer(options)
  try {
    const response = await fetch(service.url + '/collections/places/points/1')
    if (!response.ok) throw new Error(await response.text())
    console.log(await response.json())
  } finally {
    await service.close()
  }
} finally {
  database.close()
}
