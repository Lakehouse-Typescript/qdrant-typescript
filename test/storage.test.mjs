import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { spawnSync } from 'node:child_process'
import test from 'node:test'
import { openDatabase } from 'qdrant-typescript'

function directory(t) {
  const name = mkdtempSync(join(tmpdir(), 'qdrant-typescript-'))
  t.after(() => rmSync(name, { recursive: true, force: true }))
  return name
}
const big = 18446744073709551615n
const config = { vectors: { size: 2, distance: 'Cosine' } }
function populate(db) {
  db.createCollection('books', config)
  db.createPayloadIndex('books', { field_name: 'author', field_schema: 'keyword' })
  db.upsert('books', { points: [{ id: big, vector: [4, 3], payload: { author: 'Dumas' } }] })
  db.updateCollectionAliases({
    actions: [{ create_alias: { alias_name: 'current', collection_name: 'books' } }],
  })
}

test('disk ownership, restart, stable operation IDs and durable alias cleanup', (t) => {
  const path = directory(t)
  let db = openDatabase({ path })
  try {
    populate(db)
    assert.throws(() => openDatabase({ path }), /already open/)
    const snap = db.createSnapshot('books')
    const before = db.query('current', { query: [0, 1], with_payload: true, with_vector: true })
    db.close()
    db.close()
    assert.throws(() => db.count('books'), { status: 503 })
    db = openDatabase({ path })
    assert.deepEqual(db.query('current', { query: [0, 1], with_payload: true, with_vector: true }), before)
    assert.deepEqual(db.listSnapshots('books'), [snap])
    assert.deepEqual(db.facet('current', { key: 'author' }).hits, [{ value: 'Dumas', count: 1 }])
    assert.ok(
      db.setPayload('current', { points: [big], payload: { author: 'Hugo' } }).operation_id >
        before.points[0].version,
    )
    db.deleteCollection('books')
    db.close()
    db = openDatabase({ path })
    assert.deepEqual(db.getAliases(), { aliases: [] })
    db.restoreSnapshot(db.readSnapshot(snap.name, 'books'), { collection: 'copy', checksum: snap.checksum })
    assert.equal(db.getPoint('copy', big).payload.author, 'Dumas')
  } finally {
    db.close()
  }
})

test('committed writes survive SIGKILL and a rejected transaction stays invisible', (t) => {
  const path = directory(t)
  const run = spawnSync(
    process.execPath,
    [
      '--input-type=module',
      '-e',
      `
    import {openDatabase} from 'qdrant-typescript'
    const db=openDatabase({path:process.argv[1]})
    db.createCollection('events',{vectors:{size:2,distance:'Dot'}})
    db.upsert('events',{points:[{id:1,vector:[1,0]}]})
    try{
      db.batchUpdate('events',{operations:[{delete:{points:[1]}},{upsert:{points:[{id:2,vector:[1]}]}}]})
    }catch(e){if(e.status!==400)throw e}
    process.kill(process.pid,'SIGKILL')
  `,
      path,
    ],
    { encoding: 'utf8' },
  )
  assert.equal(run.signal, 'SIGKILL', run.stderr)
  const db = openDatabase({ path })
  try {
    assert.deepEqual(db.scroll('events', { with_vector: true }).points, [
      { id: 1, payload: {}, vector: [1, 0] },
    ])
  } finally {
    db.close()
  }
})

test('snapshot restoration validates the archive before replacing live collections', (t) => {
  const path = directory(t)
  const db = openDatabase({ path })
  try {
    populate(db)
    const before = db.exportSnapshot()
    const snapshot = db.createSnapshot()
    assert.equal(snapshot.size, before.length)
    assert.throws(() => db.restoreSnapshot(before), /overwrite/)
    assert.throws(() => db.restoreSnapshot(before, { checksum: 'wrong', overwrite: true }), /checksum/)
    const broken = Buffer.from(before)
    broken[12] ^= 255
    assert.throws(() => db.restoreSnapshot(broken, { overwrite: true }), /snapshot/)
    assert.equal(db.count('current').count, 1)
    db.createCollection('extra')
    db.restoreSnapshot(before, { overwrite: true })
    assert.deepEqual(db.getCollections().collections, [{ name: 'books' }])
    assert.equal(db.getPoint('current', big).payload.author, 'Dumas')
    db.deleteSnapshot(snapshot.name)
    assert.throws(() => db.readSnapshot(snapshot.name), { status: 404 })
  } finally {
    db.close()
  }
  const reopened = openDatabase({ path })
  try {
    assert.equal(reopened.count('current').count, 1)
  } finally {
    reopened.close()
  }
})

test('snapshot and restart preserve rounded cosine vectors, large coordinates and integer IDs', (t) => {
  const path = directory(t)
  let db = openDatabase({ path })
  try {
    db.createCollection('values', {
      vectors: {
        cosine: { size: 3, distance: 'Cosine', datatype: 'float16' },
        magnitude: { size: 1, distance: 'Dot' },
      },
      sparse_vectors: { weights: {} },
    })
    db.upsert('values', {
      points: [
        {
          id: big,
          vector: {
            cosine: [1, 3, 3],
            magnitude: [1e18],
            weights: { indices: [2], values: [-1e18] },
          },
          payload: { size: 1e18, external_id: big },
        },
      ],
    })
    const read = (name) => [
      db.getPoint(name, big),
      db.query(name, { using: 'magnitude', query: [1] }),
      db.query(name, { using: 'weights', query: { indices: [2], values: [1] } }),
    ]
    const initial = read('values')
    db.restoreSnapshot(db.exportSnapshot('values'), { collection: 'copy' })
    assert.deepEqual(read('copy'), initial)
    db.close()
    db = openDatabase({ path })
    assert.deepEqual(read('values'), initial)
    assert.deepEqual(read('copy'), initial)
  } finally {
    db.close()
  }
})

test('packaged CLI backup and restore keep existing files intact', (t) => {
  const path = directory(t)
  const db = openDatabase({ path })
  populate(db)
  db.close()
  const file = join(path, 'books.snapshot')
  const cli = (...args) => spawnSync(process.execPath, ['dist/cli.js', ...args], { encoding: 'utf8' })
  const backup = cli('backup', file, '--data', path)
  assert.equal(backup.status, 0, backup.stderr)
  const saved = readFileSync(file)
  assert.notEqual(cli('backup', file, '--data', path).status, 0)
  assert.deepEqual(readFileSync(file), saved)
  const copy = directory(t)
  const restore = cli('restore', file, '--data', copy)
  assert.equal(restore.status, 0, restore.stderr)
  const reopened = openDatabase({ path: copy })
  try {
    assert.deepEqual(reopened.getPoint('current', big).vector, [0.8, 0.6])
  } finally {
    reopened.close()
  }
  assert.notEqual(cli('restore', file, '--data', copy).status, 0)
})
