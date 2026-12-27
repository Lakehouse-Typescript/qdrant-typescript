import test from 'node:test'
import assert from 'node:assert/strict'
import { openDatabase } from 'qdrant-typescript'

function fixture(t) {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('docs', {
    vectors: {
      image: { size: 2, distance: 'Dot' },
      tokens: { size: 2, distance: 'Dot', multivector_config: { comparator: 'max_sim' } },
    },
    sparse_vectors: { words: {} },
  })
  db.upsert('docs', {
    points: [
      {
        id: 1,
        vector: {
          image: [1, 0],
          tokens: [
            [2, 0],
            [0, 1],
          ],
          words: { indices: [3, 1], values: [2, 1] },
        },
        payload: { tag: ['a', 'b'], quality: 2 },
      },
      {
        id: 2,
        vector: { image: [0.5, 0.5], tokens: [[1, 1]], words: { indices: [1], values: [4] } },
        payload: { tag: ['a'], quality: 3 },
      },
      { id: 3, vector: { image: [0, 1], words: { indices: [7], values: [3] } }, payload: { tag: ['c'] } },
    ],
  })
  return db
}
const image = { query: [1, 0], using: 'image', limit: 2 }
const words = { query: { indices: [1], values: [1] }, using: 'words', limit: 2 }

test('unscored pages use positional offsets and reflect inserts, deletes and payload edits', (t) => {
  const db = fixture(t)
  const page = () => db.query('docs', { offset: 1, limit: 1, with_payload: true }).points[0]
  assert.equal(page().id, 2)
  db.upsert('docs', { points: [{ id: 0, vector: { image: [1, 0] } }] })
  assert.equal(page().id, 1)
  db.setPayload('docs', { points: [1], payload: { quality: 8 } })
  assert.equal(page().payload.quality, 8)
  db.delete('docs', { points: [1] })
  assert.equal(page().id, 2)
  assert.equal(page().score, 1)
  assert.equal(page().version, 0)
  assert.deepEqual(db.query('docs', { offset: 3 }).points, [])
  const filter = { must: { has_id: [2, 3] } }
  assert.equal(db.query('docs', { filter, offset: 1 }).points[0].id, 3)
  assert.equal(
    db.query('docs', { query: [1, 0], using: 'image', filter, prefetch: { limit: 1 } }).points[0].id,
    2,
  )
})

test('filtered query offsets count matches while scroll resumes at an ID', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  db.createCollection('docs')
  const points = Array.from({ length: 100 }, (_, i) => {
    const id = (i * 37) % 100
    return { id, vector: {}, payload: { bucket: id % 20, even: id % 2 === 0 } }
  })
  db.upsert('docs', { points })
  db.createPayloadIndex('docs', { field_name: 'bucket', field_schema: 'integer' })
  const broad = { must: { key: 'even', match: { value: true } } }
  const narrow = {
    must: [{ key: 'bucket', match: { value: 3 } }],
    must_not: { has_id: [23] },
  }
  const ids = (filter, offset, limit = 2) =>
    db.query('docs', { filter, offset, limit }).points.map((p) => p.id)
  assert.deepEqual(ids(broad, 2), [4, 6])
  assert.deepEqual(ids(broad, 50), [])
  assert.deepEqual(ids(narrow, 1), [43, 63])
  assert.deepEqual(ids({ must: { has_id: [99, 101, 3, 3, 1] } }, 1), [3, 99])
  const first = db.scroll('docs', { filter: narrow, offset: 4, limit: 2 })
  assert.deepEqual(
    first.points.map((p) => p.id),
    [43, 63],
  )
  assert.equal(first.next_page_offset, 83)
  db.setPayload('docs', { points: [43], payload: { bucket: 9 } })
  db.setPayload('docs', { points: [7], payload: { bucket: 3 } })
  assert.deepEqual(ids(narrow, 1), [7, 63])
})
test('sparse postings respect overlap, sorted storage, replacement and deletion', (t) => {
  const db = fixture(t)
  assert.deepEqual(
    db.query('docs', words).points.map((p) => p.id),
    [2, 1],
  )
  assert.deepEqual(db.getPoint('docs', 1, { with_vector: ['words'] }).vector.words, {
    indices: [1, 3],
    values: [1, 2],
  })
  db.updateVectors('docs', { points: [{ id: 1, vector: { words: { indices: [7], values: [2] } } }] })
  db.deleteVectors('docs', { points: [2], vector: ['words'] })
  assert.deepEqual(db.query('docs', words).points, [])
  assert.equal(db.query('docs', image).points.length, 2)
  assert.throws(() => db.query('docs', { ...words, query: { indices: [1, 1], values: [1, 2] } }))
})

test('multivector MaxSim and dense reranking honor candidate sets', (t) => {
  const db = fixture(t)
  const query = [
    [1, 0],
    [0, 1],
  ]
  assert.deepEqual(
    db.query('docs', { using: 'tokens', query }).points.map((p) => p.score),
    [3, 2],
  )
  const candidates = { ...words, limit: 1 }
  assert.equal(db.query('docs', { ...image, prefetch: candidates }).points[0].id, 2)
  assert.equal(
    db.query('docs', { ...image, prefetch: candidates, filter: { must: { has_id: [1] } } }).points[0].id,
    1,
  )
  db.deleteVectorName('docs', 'tokens')
  assert.equal('tokens' in db.getPoint('docs', 1).vector, false)
  assert.throws(() => db.query('docs', { using: 'tokens', query }))
  db.createVectorName('docs', 'tokens', {
    dense: { size: 2, distance: 'Euclid', multivector_config: { comparator: 'max_sim' } },
  })
  db.updateVectors('docs', { points: [{ id: 1, vector: { tokens: [[0, 0]] } }] })
  assert.equal(
    db.query('docs', {
      using: 'tokens',
      query: [
        [3, 0],
        [0, 4],
      ],
    }).points[0].score,
    5,
  )
})

test('RRF, weighted fusion, DBSF, and nested prefetch score provenance', (t) => {
  const db = fixture(t)
  const prefetch = [{ ...image, prefetch: image }, words]
  const fused = db.query('docs', { prefetch, query: { fusion: 'rrf' }, with_prefetch_scores: true })
  assert.deepEqual(
    fused.points.map((p) => p.id),
    [1, 2],
  )
  assert.ok(Math.abs(fused.points[0].score - (1 / 2 + 1 / 3)) < 1e-6)
  assert.deepEqual(fused.points[0].prefetch, [{ score: 1, prefetch: [{ score: 1 }] }, { score: 1 }])
  const weighted = db.query('docs', { prefetch, query: { rrf: { k: 2, weights: [0, 1] } } })
  assert.equal(weighted.points[0].id, 2)
  const dbsf = db.query('docs', { prefetch, query: { fusion: 'dbsf' } })
  assert.deepEqual(
    dbsf.points.map((p) => p.score),
    [1, 1],
  )
  assert.throws(() => db.query('docs', { prefetch, query: { rrf: { weights: [1] } } }))
  assert.throws(() => db.query('docs', { query: { fusion: 'rrf' } }))
})

test('formulas use score variables, conditions, defaults and decay curves', (t) => {
  const db = fixture(t)
  const boost = { key: 'tag', match: { value: 'b' } }
  const req = {
    prefetch: [{ ...image, limit: 3 }, words],
    query: {
      formula: { sum: ['$score', { mult: [0.5, '$score[1]'] }, 'quality', { mult: [4, boost] }] },
      defaults: { quality: 1 },
    },
  }
  assert.deepEqual(
    db.query('docs', req).points.map((p) => [p.id, p.score]),
    [
      [1, 7.5],
      [2, 5.5],
      [3, 1],
    ],
  )
  const decayed = db.query('docs', {
    prefetch: image,
    query: { formula: { gauss_decay: { x: 'quality', target: 3, scale: 1 } } },
  })
  assert.deepEqual(
    decayed.points.map((p) => p.score),
    [1, 0.5],
  )
  assert.throws(() => db.query('docs', { prefetch: image, query: { formula: 'missing' } }))
})

test('query by example, discovery, relevance feedback and grouped lookup', (t) => {
  const db = fixture(t)
  const run = (query) => db.query('docs', { query, using: 'image' }).points
  assert.deepEqual(
    run({ recommend: { positive: [1], negative: [3] } }).map((p) => p.id),
    [2],
  )
  assert.equal(run({ discover: { target: [1, 0], context: [{ positive: 1, negative: 3 }] } })[0].id, 2)
  assert.equal(
    run({
      relevance_feedback: {
        target: [1, 0],
        feedback: [
          { example: 2, score: 1 },
          { example: 3, score: 0 },
        ],
        strategy: { naive: { a: 1, b: 1, c: 1 } },
      },
    })[0].score,
    1.5,
  )
  db.createCollection('groups')
  db.upsert('groups', { points: [{ id: 5, vector: {}, payload: { title: 'Found' } }] })
  db.setPayload('docs', { points: [1, 2], payload: { group: 5 } })
  const { groups } = db.queryGroups('docs', {
    ...image,
    group_by: 'group',
    group_size: 2,
    with_lookup: 'groups',
  })
  assert.equal(groups[0].lookup.payload.title, 'Found')
  assert.equal(groups[0].hits.length, 2)
})

test('text index updates BM25 statistics and phrase matches', (t) => {
  const db = fixture(t)
  db.createPayloadIndex('docs', {
    field_name: 'title',
    field_schema: { type: 'text', scoring: true, phrase_matching: true },
  })
  for (const [id, title] of [
    [1, 'Old old news'],
    [2, 'New news'],
    [3, 'old news reel'],
  ]) {
    db.setPayload('docs', { points: [id], payload: { title } })
  }
  const query = { using: 'title', query: { text: 'OLD' } }
  assert.deepEqual(
    db.query('docs', query).points.map((p) => p.id),
    [1, 3],
  )
  assert.equal(
    db.count('docs', { filter: { must: { key: 'title', match: { phrase: 'old news' } } } }).count,
    2,
  )
  db.delete('docs', { points: [1] })
  assert.deepEqual(
    db.query('docs', query).points.map((p) => p.id),
    [3],
  )
})

test('BM25 documents use compatible token IDs and exclude empty vectors from global IDF', (t) => {
  const db = openDatabase()
  t.after(() => db.close())
  const doc = (text) => ({ model: 'qdrant/bm25', text })
  db.createCollection('items', { sparse_vectors: { text: { modifier: 'idf' } } })
  db.upsert('items', {
    points: [
      'cat',
      'cats',
      'foxes',
      'hello world',
      'the quick brown fox jumps over the lazy dog',
      'new york',
      'a',
      'runners running',
    ].map((text, id) => ({ id, vector: { text: doc(text) } })),
  })
  assert.deepEqual(db.getPoint('items', 1).vector.text, { indices: [1751422759], values: [1.6877434] })
  const req = { using: 'text', query: doc('cats') }
  assert.deepEqual(
    db.query('items', req).points.map((p) => p.score),
    [1.9631001, 1.9631001],
  )
  const corpus = { must: { has_id: [0, 1, 6] } }
  const filtered = db.query('items', { ...req, params: { idf: { corpus } } })
  assert.ok(Math.abs(filtered.points[0].score - 0.79324555) < 1e-6)
})

test('code text ranks whole identifiers and filters constituent words', (t) => {
  const db = fixture(t)
  db.createPayloadIndex('docs', {
    field_name: 'body',
    field_schema: { type: 'text', tokenizer: 'code', scoring: true },
  })
  const examples = ['openStore(index)', 'open_store(index)', 'Open a local store']
  for (const [i, body] of examples.entries()) db.setPayload('docs', { points: [i + 1], payload: { body } })
  const hits = db.query('docs', { query: { text: 'openStore' }, using: 'body' }).points
  assert.deepEqual(
    hits.map((p) => p.id),
    [1, 2, 3],
  )
  assert.ok(hits[1].score > hits[2].score)
  assert.equal(db.count('docs', { filter: { must: { key: 'body', match: { text: 'openStore' } } } }).count, 3)
  db.deletePayloadIndex('docs', 'body')
  assert.throws(() => db.query('docs', { query: { text: 'openStore' }, using: 'body' }))
})

test('arithmetic, datetime and geographical scoring use payload defaults', (t) => {
  const db = fixture(t)
  db.setPayload('docs', {
    points: [1],
    payload: { at: '1970-01-01T00:00:10Z', location: { lon: 0, lat: 0 } },
  })
  const prefetch = { ...image, limit: 1 }
  const run = (formula) => db.query('docs', { prefetch, query: { formula } }).points[0].score
  assert.equal(run({ div: { left: { pow: { base: 2, exponent: 4 } }, right: { sqrt: 4 } } }), 8)
  assert.equal(run({ div: { left: 42, right: 0, by_zero_default: 7 } }), 7)
  assert.equal(run({ sum: [{ abs: { neg: 1 } }, { min: [2, 3] }, { max: [4, 5] }] }), 8)
  assert.equal(run({ sum: [{ datetime_key: 'at' }, { neg: { datetime: '1970-01-01T00:00:01Z' } }] }), 9)
  assert.equal(run({ geo_distance: { origin: { lon: 0, lat: 0 }, to: 'location' } }), 0)
  assert.equal(run({ exp_decay: { x: 10, scale: 10 } }), 0.5)
  assert.equal(run({ lin_decay: { x: 5, scale: 10 } }), 0.75)
  assert.throws(() => run({ ln: -1 }), /finite/)
})

test('zero-diversity MMR preserves relevance order, candidate bounds and page offsets', (t) => {
  const db = fixture(t)
  const nearest = [1, 1]
  const plain = db.query('docs', { using: 'image', query: nearest, limit: 3 }).points
  for (const [limit, offset, candidates_limit] of [
    [1, 0, 3],
    [2, 1, 3],
    [2, 1, 2],
    [1, 2, 1],
  ]) {
    const query = { nearest, mmr: { diversity: 0, candidates_limit } }
    const { points } = db.query('docs', { using: 'image', query, offset, limit })
    assert.deepEqual(points, plain.slice(0, candidates_limit).slice(offset, offset + limit))
  }
})

test('MMR selects different results while retaining original scores and both matrix forms agree', (t) => {
  const db = fixture(t)
  const hits = db.query('docs', {
    query: { nearest: [1, 0], mmr: { diversity: 1, candidates_limit: 3 } },
    using: 'image',
    limit: 2,
  }).points
  assert.deepEqual(
    hits.map((p) => [p.id, p.score]),
    [
      [1, 1],
      [3, 0],
    ],
  )
  const req = { using: 'image', sample: 3, limit: 2 }
  const matrix = db.searchMatrixOffsets('docs', req)
  const pairs = db.searchMatrixPairs('docs', req).pairs
  assert.equal(pairs.length, 6)
  assert.deepEqual(
    pairs,
    matrix.scores.map((score, i) => ({
      a: matrix.ids[matrix.offsets_row[i]],
      b: matrix.ids[matrix.offsets_col[i]],
      score,
    })),
  )
  assert.ok(pairs.every((pair) => pair.a !== pair.b))
  assert.deepEqual(db.query('docs', { query: { sample: 'random' }, limit: 2 }).points.length, 2)
})

test('recommendation strategies and cross-collection lookup', (t) => {
  const db = fixture(t)
  db.createCollection('examples', { vectors: { size: 2, distance: 'Dot' } })
  db.upsert('examples', { points: [{ id: 1, vector: [0, 1] }] })
  assert.deepEqual(
    db
      .query('docs', { lookup_from: { collection: 'examples' }, query: 1, using: 'image' })
      .points.map((p) => p.id),
    [3, 2, 1],
  )
  const req = { using: 'image', positive: [1], negative: [3] }
  assert.equal(db.recommend('docs', { ...req, strategy: 'best_score' })[0].id, 2)
  assert.equal(db.recommend('docs', { ...req, strategy: 'sum_scores' })[0].score, 0)
  assert.equal(
    db.query('docs', { using: 'image', query: { context: [{ positive: 1, negative: 3 }] } }).points[0].id,
    2,
  )
})
