import { document } from './bm25.js'
import {
  check,
  compareId,
  finite,
  integer,
  missing,
  own,
  validate,
  pointId,
  type StoredPoint,
} from './core.js'
import type { Collection, Lookup } from './collection.js'
import type {
  ContextPair,
  OrderValue,
  PointId,
  QueryRequest,
  Recommendation,
  RelevanceFeedback,
  Vector,
  VectorInput,
} from './types.js'
import {
  type Metric,
  average,
  denseScore,
  isSparse,
  metric,
  multi,
  prepare,
  score,
  smaller,
} from './vectors.js'

export interface Hit {
  point: StoredPoint
  score: number
  order_value?: OrderValue
  unscored?: boolean
  prefetch?: (Hit | undefined)[]
}

function compare(a: Hit, b: Hit, asc: boolean) {
  return (asc ? a.score - b.score : b.score - a.score) || compareId(a.point.id, b.point.id)
}

// Keep the worst retained hit at the root so the scan uses O(limit + offset) space.
function topHits(limit: number, asc: boolean, threshold?: number) {
  const heap: Hit[] = []
  const cutoff = threshold == null ? undefined : Math.fround(threshold)
  const worse = (a: Hit, b: Hit) => compare(a, b, asc) > 0
  function add(hit: Hit) {
    if (cutoff != null && (asc ? Math.fround(hit.score) >= cutoff : Math.fround(hit.score) <= cutoff)) {
      return
    }
    if (heap.length < limit) {
      let i = heap.length
      while (i > 0) {
        const parent = (i - 1) >> 1
        if (!worse(hit, heap[parent])) break
        heap[i] = heap[parent]
        i = parent
      }
      heap[i] = hit
    } else if (worse(heap[0], hit)) {
      let i = 0
      for (;;) {
        let next = 2 * i + 1
        if (next >= heap.length) break
        if (next + 1 < heap.length && worse(heap[next + 1], heap[next])) next++
        if (!worse(heap[next], hit)) break
        heap[i] = heap[next]
        i = next
      }
      heap[i] = hit
    }
  }
  function consider(point: StoredPoint, score: number) {
    // Most points miss the current cutoff. Only allocate a hit for candidates
    // that can enter the heap, including ties decided by point ID.
    if (heap.length === limit && (asc ? score > heap[0].score : score < heap[0].score)) {
      return
    }
    add({ point, score })
  }
  return { add, consider, sorted: () => heap.sort((a, b) => compare(a, b, asc)) }
}

export function best(rows: Iterable<Hit>, limit: number, asc: boolean, threshold?: number) {
  const hits = topHits(limit, asc, threshold)
  for (const hit of rows) {
    hits.add(hit)
  }
  return hits.sorted()
}

export function fusion(lists: Hit[][], mode: 'rrf' | 'dbsf', k = 2, weights?: number[]) {
  check(lists.length, 'Fusion requires at least one prefetch')
  check(mode === 'rrf' || mode === 'dbsf', 'Invalid fusion strategy')
  integer(k, 'RRF k', 1)
  check(
    weights == null ||
      (Array.isArray(weights) &&
        weights.length === lists.length &&
        weights.every((w) => finite(w) && w >= 0)),
    'Expected one nonnegative weight per prefetch',
  )
  const hits = new Map<PointId, Hit>()
  lists.forEach((list, i) => {
    const weight = weights?.[i] ?? 1
    let mean = 0,
      variance = 0
    if (mode === 'dbsf') {
      for (const [j, hit] of list.entries()) {
        const delta = hit.score - mean
        mean += delta / (j + 1)
        variance += delta * (hit.score - mean)
      }
    }
    const width = list.length < 2 ? 0 : 6 * Math.sqrt(variance / (list.length - 1))
    for (const [pos, { point, score }] of list.entries()) {
      const part =
        mode === 'rrf'
          ? weight === 0
            ? 0
            : 1 / ((pos + 1) / weight + k - 1)
          : weight * (width === 0 ? 0.5 : 0.5 + (score - mean) / width)
      const prior = hits.get(point.id)
      if (prior) prior.score += part
      else hits.set(point.id, { point, score: part })
    }
  })
  return hits.values()
}

function sigmoid(x: number) {
  return x / (1 + Math.abs(x))
}
function similarity(a: Vector, b: Vector, distance: Metric) {
  const value = score(a, b, distance)
  return distance === 'Euclid' ? -value * value : distance === 'Manhattan' ? -value : value
}
function recommend(options: Recommendation, resolve: (x: VectorInput) => Vector, distance: Metric) {
  const { positive = [], negative = [], strategy = 'average_vector' } = options
  validate(
    Array.isArray(positive) && Array.isArray(negative) && (positive.length || negative.length),
    'Recommendation requires examples',
  )
  const pos = positive.map(resolve),
    neg = negative.map(resolve)
  if (strategy === 'average_vector') return average(pos, neg)
  check(strategy === 'sum_scores' || strategy === 'best_score', 'Unknown recommendation strategy')
  return (v: Vector) => {
    const sum = strategy === 'sum_scores'
    function combine(rows: Vector[]) {
      let value = sum ? 0 : -Infinity
      for (const row of rows) {
        const s = similarity(row, v, distance)
        value = sum ? value + s : Math.max(value, s)
      }
      return value
    }
    const a = combine(pos),
      b = combine(neg)
    if (sum) return a - b
    return a > b ? 0.5 + 0.5 * sigmoid(a) : -0.5 - 0.5 * sigmoid(b)
  }
}
function discovery(
  context: ContextPair[],
  target: VectorInput | undefined,
  resolve: (x: VectorInput) => Vector,
  distance: Metric,
) {
  check(Array.isArray(context) && (context.length || target != null), 'Expected discovery context or target')
  const pairs = context.map((pair) => [resolve(pair?.positive), resolve(pair?.negative)])
  const vector = target == null ? undefined : resolve(target)
  return (v: Vector) => {
    let result = 0
    for (const [positive, negative] of pairs) {
      const diff = similarity(positive, v, distance) - similarity(negative, v, distance)
      result += vector ? Math.sign(diff) : sigmoid(Math.min(0, diff - 2 ** -23))
    }
    return vector ? result + 0.5 + 0.5 * sigmoid(similarity(vector, v, distance)) : result
  }
}

function feedback(input: RelevanceFeedback, resolve: (x: VectorInput) => Vector, distance: Metric) {
  validate(Array.isArray(input?.feedback) && input.feedback.length, 'feedback elements must be non-empty')
  const { a, b, c } = input.strategy?.naive ?? {}
  check(finite(a) && finite(b) && finite(c), 'Expected naive feedback coefficients')
  validate(
    b >= 0,
    'internal.query.relevance_feedback.strategy.naive.b: value ' +
      (Number.isInteger(b) ? b.toFixed(1) : b) +
      ' invalid, must be 0.0 or larger',
  )
  const target = resolve(input.target)
  const items = input.feedback.map((item) => {
    check(finite(item?.score), 'Expected feedback scores')
    return { v: resolve(item.example), score: item.score, weight: 0 }
  })
  for (let i = 0; i < items.length; i++)
    for (let j = 0; j < i; j++) {
      const diff = items[i].score - items[j].score
      if (diff === 0) continue
      const weight = Math.sign(diff) * Math.abs(diff) ** b * c
      items[i].weight += weight
      items[j].weight -= weight
    }
  return (v: Vector) =>
    items.reduce(
      (sum, x) => sum + x.weight * similarity(x.v, v, distance),
      a * similarity(target, v, distance),
    )
}

export function vectorPlan(c: Collection, req: QueryRequest, lookup: Lookup) {
  const { query, using: key = '', lookup_from: from } = req
  check(query != null, 'Expected a vector query')
  const distance = metric(c.config, key)
  const idf = req.params?.idf
  if (idf != null)
    check(
      c.config.sparse_vectors?.[key]?.modifier?.toLowerCase() === 'idf' &&
        (idf === 'global' || (typeof idf === 'object' && idf.corpus != null)),
      'The idf parameter requires an IDF-enabled sparse vector and a valid corpus',
    )
  const ignored = new Set<PointId>()
  const resolve = (x: VectorInput) => {
    if (typeof x === 'string' || typeof x === 'number' || typeof x === 'bigint') {
      const source = from ? lookup(from.collection) : c
      const sourceKey = from ? (from.vector ?? '') : key
      const id = pointId(x)
      const point = source.points.get(id) ?? missing(id)
      metric(source.config, sourceKey)
      const vector = own(point.vectors, sourceKey) ?? missing(id)
      if (source === c) ignored.add(id)
      return prepare(c.config, key, vector, 'query')
    }
    return prepare(c.config, key, x, 'query')
  }
  let input: Vector | ((v: Vector) => number)
  let mmr: { diversity?: number; candidates_limit?: number } | undefined
  if (
    typeof query !== 'object' ||
    Array.isArray(query) ||
    query instanceof Float32Array ||
    isSparse(query) ||
    document(query)
  )
    input = resolve(query)
  else if ('nearest' in query) {
    input = resolve(query.nearest)
    mmr = query.mmr
    if (mmr) check(typeof mmr === 'object', 'MMR requires parameters')
  } else if ('recommend' in query) {
    check(!!query.recommend, 'Missing recommendation')
    input = recommend(query.recommend, resolve, distance)
    if (typeof input !== 'function') input = prepare(c.config, key, input, 'query')
  } else if ('discover' in query) {
    check(query.discover?.target != null, 'Missing discovery target')
    input = discovery(query.discover.context ?? [], query.discover.target, resolve, distance)
  } else if ('relevance_feedback' in query) input = feedback(query.relevance_feedback, resolve, distance)
  else if ('context' in query) input = discovery(query.context, undefined, resolve, distance)
  else check(false, 'Unknown query')
  const asc = typeof input !== 'function' && smaller(distance)
  let ids: Set<PointId> | undefined
  if (isSparse(input)) {
    const sparse = c.sparseQuery(key, input, typeof idf === 'object' ? idf?.corpus : undefined)
    ids = sparse.ids
    input = sparse.vector
  }
  // A named vector has a single representation across its collection. Resolve the
  // dense scoring path once instead of rechecking both operands for every point.
  const dense = Array.isArray(input) && !multi(input) ? input : undefined
  let rank: (vector: Vector) => number
  if (typeof input === 'function') {
    rank = input
  } else if (dense) {
    rank = (vector) => denseScore(dense, vector as number[], distance)
  } else {
    const queryVector = input
    rank = (vector) => score(queryVector, vector, distance)
  }
  function run(points: Iterable<StoredPoint>, limit: number, threshold?: number) {
    const hits = topHits(limit, asc, threshold)
    for (const point of points) {
      if ((ignored.size && ignored.has(point.id)) || (ids && !ids.has(point.id))) {
        continue
      }
      const vector = own(point.vectors, key)
      if (vector) {
        const value = rank(vector)
        check(finite(value), 'Score exceeds the supported range')
        hits.consider(point, value)
      }
    }
    return hits.sorted()
  }
  return { ids, run, mmr, distance, key, dense, ignored: ignored.size }
}

export function diversify(rows: Hit[], limit: number, key: string, distance: Metric, diversity = 0.5) {
  check(finite(diversity) && diversity >= 0 && diversity <= 1, 'MMR diversity must be in [0, 1]')
  // The candidate list already has relevance order, including deterministic score ties.
  if (diversity === 0 || limit <= 1 || rows.length <= 1) return rows.slice(0, limit)
  const result = [rows[0]]
  const candidates = rows.slice(1).map((hit) => ({ hit, overlap: -Infinity }))
  while (candidates.length && result.length < limit) {
    const last = result[result.length - 1].point.vectors[key]
    let bestScore = -Infinity,
      index = 0
    candidates.forEach((item, i) => {
      item.overlap = Math.max(item.overlap, similarity(last, item.hit.point.vectors[key], distance))
      const relevance = smaller(distance) ? -item.hit.score : item.hit.score
      const value = (1 - diversity) * relevance - diversity * item.overlap
      if (value > bestScore) {
        index = i
        bestScore = value
      }
    })
    result.push(candidates.splice(index, 1)[0].hit)
  }
  return result
}
