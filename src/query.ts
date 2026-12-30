import type { Collection, Lookup } from './collection.js'
import {
  check,
  compareId,
  finite,
  integer,
  object,
  own,
  pointId,
  QdrantError,
  validate,
  type StoredPoint,
} from './core.js'
import { list, type Predicate } from './filter.js'
import { formula } from './formula.js'
import { fields, path, projector } from './paths.js'
import { best, diversify, fusion, vectorPlan, type Hit } from './ranking.js'
import type {
  FacetRequest,
  Group,
  GroupRequest,
  MatrixRequest,
  PointId,
  PrefetchScore,
  QueryRequest,
  ScoredPoint,
  Scroll,
  SearchRequest,
} from './types.js'
import { displayFloat, metric, score, smaller } from './vectors.js'

function shuffle<T>(rows: T[], size = rows.length) {
  for (let i = 0; i < Math.min(size, rows.length); i++) {
    const j = i + Math.floor(Math.random() * (rows.length - i))
    ;[rows[i], rows[j]] = [rows[j], rows[i]]
  }
  return rows.slice(0, size)
}
function pageSize(limit: number) {
  if (limit === 0)
    throw new QdrantError(
      422,
      'Validation error in JSON body: [internal.limit: value 0 invalid, must be 1 or larger]',
    )
  if (typeof limit === 'bigint' && limit > 0n && limit <= 18446744073709551615n)
    return Number.MAX_SAFE_INTEGER
  return integer(limit, 'Limit', 1)
}
function run(
  c: Collection,
  req: QueryRequest,
  lookup: Lookup,
  depth = 0,
  parent?: Predicate,
  includeScores = false,
  requestedLimit?: number,
): Hit[] {
  check(depth < 32 && Boolean(object(req)), 'Invalid query or prefetch depth')
  const { query: q, score_threshold: threshold, filter } = req
  const limit = pageSize(req.limit ?? 10),
    offset = integer(req.offset ?? 0, 'Offset')
  const size = Math.min(offset + limit, Number.MAX_SAFE_INTEGER)
  if (req.lookup_from) lookup(req.lookup_from.collection)
  if (req.params?.hnsw_ef != null)
    validate(Number.isInteger(req.params.hnsw_ef) && req.params.hnsw_ef > 0, 'hnsw_ef must be positive')
  if (req.params?.filtered_hnsw !== undefined)
    validate(typeof req.params.filtered_hnsw === 'boolean', 'filtered_hnsw must be boolean')
  c.limits.query(c, req, requestedLimit ?? limit, depth > 0)
  if (threshold != null) {
    check(finite(threshold), 'Expected a finite score threshold')
    if (q == null)
      throw new QdrantError(
        400,
        "Bad request: A query is needed to use the score_threshold. Can't have score_threshold without defining a query.",
      )
    if (object(q) && 'order_by' in q)
      throw new QdrantError(400, "Bad request: Can't use score_threshold with an order_by query.")
  }
  const match = c.filter(filter)
  const inherited: Predicate = (p) => match(p) && (!parent || parent(p))
  const track = includeScores || req.with_prefetch_scores === true
  const lists = list(req.prefetch).map((sub) => run(c, sub, lookup, depth + 1, inherited, track))
  if (lists.length && q == null)
    throw new QdrantError(
      400,
      "Bad request: A query is needed to merge the prefetches. Can't have prefetches without defining a query.",
    )
  if (q == null) {
    // Unscored queries use the same ID order as scroll, with a positional offset.
    if (!filter && !parent)
      return c.orderedIds.slice(offset, size).map((id) => ({
        point: c.points.get(id)!,
        score: 1,
        unscored: true,
      }))
    const page: Hit[] = []
    let skipped = 0
    for (const point of c.inIdOrder(filter, undefined, inherited)) {
      if (skipped++ < offset) continue
      page.push({ point, score: 1, unscored: true })
      if (page.length === limit) break
    }
    return page
  }
  const sources = lists.map((rows) => new Map(rows.map((h) => [h.point.id, h])))
  const candidates = lists.length ? new Set(sources.flatMap((m) => [...m.keys()])) : undefined
  const at = (id: PointId) => sources.map((source) => source.get(id))
  const points = (base = candidates) => c.matching(filter, base, parent)
  let rows: Hit[]
  if (object(q) && ('order_by' in q || 'sample' in q)) {
    check(threshold == null, 'Score threshold requires a scored query')
    if ('sample' in q) {
      check(q.sample === 'random', 'Expected random sampling')
      rows = shuffle([...points()], size).map((point) => ({ point, score: 1, unscored: true }))
    } else
      rows = c
        .ordered(points(), q.order_by)
        .slice(0, size)
        .map(({ point, order_value }) => ({ point, score: 1, unscored: true, order_value }))
  } else if (object(q) && ('fusion' in q || 'rrf' in q || 'dbsf' in q)) {
    if (req.using != null)
      throw new QdrantError(400, "Bad request: Fusion queries cannot be combined with the 'using' field.")
    const mode = 'fusion' in q ? q.fusion : 'rrf' in q ? 'rrf' : 'dbsf'
    const k = 'rrf' in q ? q.rrf?.k : undefined
    const weights = 'rrf' in q ? q.rrf?.weights : 'dbsf' in q ? q.dbsf?.weights : undefined
    rows = best(fusion(lists, mode, k, weights), size, false, threshold)
  } else if (object(q) && 'formula' in q) {
    check(lists.length, 'Formula requires at least one prefetch')
    const evaluate = formula(q.formula, q.defaults, c.text, (key) => {
      if (c.limits.config?.unindexed_filtering_retrieve === false)
        check(c.indexes.has(key), 'Index required for ' + key + ' in formula expression')
    })
    function* rerank() {
      for (const point of points())
        yield {
          point,
          score: evaluate(
            point,
            at(point.id).map((h) => h?.score),
          ),
        }
    }
    rows = best(rerank(), size, false, threshold)
  } else if (object(q) && 'text' in q && !('model' in q)) {
    check(req.using, 'A text query needs `using` to select the field')
    const index = c.indexes.get(req.using)
    check(index?.type === 'text', 'Expected a text index on ' + req.using + ', which has none')
    const text = typeof q.text === 'string' ? { query: q.text } : q.text
    const params = text?.scoring?.bm25
    const scores = index.bm25(text?.query, params?.k ?? params?.k1, params?.b)
    function* matches() {
      for (const point of points(candidates ?? new Set(scores.keys()))) {
        const value = scores.get(point.id)
        if (value != null) yield { point, score: value }
      }
    }
    rows = best(matches(), size, false, threshold)
  } else {
    const plan = vectorPlan(c, req, lookup)
    const top = plan.mmr
      ? integer(plan.mmr.candidates_limit ?? Math.max(100, size), 'MMR candidates', 1)
      : size
    const ef = req.params?.hnsw_ef
    const approximate =
      ef != null &&
      plan.dense &&
      !req.params?.exact &&
      (!filter || req.params?.filtered_hnsw) &&
      !parent &&
      !candidates
        ? c.approximate(plan.key, plan.dense, ef, top + plan.ignored, filter, match)
        : undefined
    const ids = candidates ?? plan.ids ?? approximate
    rows = plan.run(ids || filter || parent ? points(ids) : c.points.values(), top, threshold)
    if (plan.mmr) rows = diversify(rows, size, plan.key, plan.distance, plan.mmr.diversity)
  }
  const result = rows.slice(offset, size)
  if (track && lists.length) for (const hit of result) hit.prefetch = at(hit.point.id)
  return result
}
function prefetchScore(h: Hit | undefined): PrefetchScore | null {
  if (!h) return null
  return {
    score: h.unscored ? null : displayFloat(h.score),
    ...(h.prefetch ? { prefetch: h.prefetch.map(prefetchScore) } : {}),
  }
}
function scored(c: Collection, req: QueryRequest) {
  const project = projector(c.config, req)
  return (hit: Hit): ScoredPoint => ({
    ...project(hit.point),
    score: displayFloat(hit.score),
    version: hit.unscored ? 0 : hit.point.version,
    ...(hit.order_value != null ? { order_value: hit.order_value } : {}),
    ...(hit.prefetch ? { prefetch: hit.prefetch.map(prefetchScore) } : {}),
  })
}
export function query(c: Collection, req: QueryRequest, lookup: Lookup) {
  return { points: run(c, req, lookup).map(scored(c, req)) }
}
export function searchRequest(req: SearchRequest): QueryRequest {
  const { vector, ...args } = req
  check(
    Array.isArray(vector) ||
      vector instanceof Float32Array ||
      (object(vector) && typeof vector.name === 'string' && vector.vector != null),
    'Expected a search vector',
  )
  return Array.isArray(vector) || vector instanceof Float32Array
    ? { ...args, query: vector }
    : { ...args, using: vector.name, query: vector.vector }
}
export function groups(c: Collection, req: GroupRequest, lookup: Lookup) {
  const key = path(req.group_by)
  const limit = pageSize(req.limit ?? 10),
    size = pageSize(req.group_size ?? 3)
  if (c.limits.config?.unindexed_filtering_retrieve === false) {
    const field = c.indexes.get(req.group_by)
    const reason = field
      ? 'Index of type "' + field.type[0].toUpperCase() + field.type.slice(1) + '" found'
      : 'Index required but not found'
    check(
      field && ['keyword', 'integer', 'uuid'].includes(field.type) && field.params.lookup !== false,
      reason + ' for "' + req.group_by + '". Help: Create an index supporting `match` for this key.',
    )
  }
  const byId = new Map<string | number, Group>()
  const project = scored(c, req)
  const target = typeof req.with_lookup === 'string' ? { collection: req.with_lookup } : req.with_lookup
  const other = target ? lookup(target.collection) : undefined
  const join = other ? projector(other.config, target!, true) : undefined
  for (const hit of run(
    c,
    { ...req, limit: Math.max(1, c.points.size) },
    lookup,
    0,
    undefined,
    false,
    limit * size,
  )) {
    for (const value of new Set(fields(hit.point.payload, key))) {
      if (typeof value !== 'string' && !(typeof value === 'number' && Number.isSafeInteger(value))) continue
      let group = byId.get(value)
      if (!group) {
        if (byId.size >= limit) continue
        group = { id: value, hits: [] }
        if (other && join) {
          let p: StoredPoint | undefined
          try {
            p = other.points.get(pointId(value))
          } catch (error) {
            if (!(error instanceof QdrantError)) throw error
          }
          group.lookup = p ? join(p) : null
        }
        byId.set(value, group)
      }
      if (group.hits.length < size && !group.hits.some((item) => item.id === hit.point.id))
        group.hits.push(project(hit))
    }
  }
  return { groups: [...byId.values()] }
}
export function scroll(c: Collection, req: Scroll) {
  const { offset, order_by: order } = req
  const limit = pageSize(req.limit ?? 10),
    project = projector(c.config, req, true)
  check(offset == null || order == null, 'Offset cannot be used with order_by')
  c.limits.read(c, req.filter, limit)
  const from = offset == null ? undefined : pointId(offset)
  if (order == null) {
    const page = c.page(req.filter, from, limit)
    return { points: page.points.map(project), next_page_offset: page.next_page_offset }
  }
  const rows = c.ordered(c.matching(req.filter), order)
  return {
    points: rows.slice(0, limit).map(({ point, order_value }) => ({
      ...project(point),
      ...(order_value == null ? {} : { order_value }),
    })),
    next_page_offset: null,
  }
}
export function facet(c: Collection, req: FacetRequest) {
  c.limits.read(c, req.filter, req.limit ?? 10)
  const index = c.indexes.get(req.key)
  check(
    index && ['integer', 'keyword', 'bool', 'uuid'].includes(index.type) && index.params.lookup !== false,
    'A match index is required for ' + req.key,
  )
  const matches = req.filter ? c.filter(req.filter) : undefined
  const hits = []
  for (const [value, ids] of index.postings) {
    let count = ids.size
    if (matches) {
      count = 0
      for (const id of ids) if (matches(c.points.get(id)!)) count++
    }
    if (count) hits.push({ value, count })
  }
  hits.sort((a, b) => b.count - a.count || (a.value < b.value ? -1 : a.value > b.value ? 1 : 0))
  return { hits: hits.slice(0, integer(req.limit ?? 10, 'Facet limit')) }
}

export function matrix(c: Collection, req: MatrixRequest) {
  const key = req.using ?? '',
    distance = metric(c.config, key)
  const sample = integer(req.sample ?? 10, 'Sample', 1),
    limit = pageSize(req.limit ?? 3)
  c.limits.read(c, req.filter, sample * limit)
  const rows = shuffle([...c.matching(req.filter, undefined, (p) => own(p.vectors, key) != null)], sample)
  rows.sort((a, b) => compareId(a.id, b.id))
  const ids = rows.map((p) => p.id)
  const offsets_row: number[] = [],
    offsets_col: number[] = [],
    scores: number[] = []
  const positions = new Map(ids.map((id, i) => [id, i]))
  for (const [i, p] of rows.entries()) {
    function* others() {
      for (const point of rows)
        if (p !== point) yield { point, score: score(p.vectors[key], point.vectors[key], distance) }
    }
    for (const hit of best(others(), limit, smaller(distance))) {
      offsets_row.push(i)
      offsets_col.push(positions.get(hit.point.id)!)
      scores.push(displayFloat(hit.score))
    }
  }
  return { ids, offsets_row, offsets_col, scores }
}
