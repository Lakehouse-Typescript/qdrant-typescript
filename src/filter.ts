import { english, stem } from './english.js'
import {
  check,
  finite,
  integer,
  object,
  pointId,
  payloadBigInt,
  QdrantError,
  string,
  validate,
  type StoredPoint,
} from './core.js'
import { fields, path, read } from './paths.js'
import type { Bounds, Condition, FieldCondition, Filter, GeoPoint, Match, Payload } from './types.js'

export type Predicate = (point: StoredPoint) => boolean
export type TextConfig = (key: string) => Payload | undefined

export function isGeo(v: unknown): v is GeoPoint {
  return object(v) && finite(v.lon) && Math.abs(v.lon) <= 180 && finite(v.lat) && Math.abs(v.lat) <= 90
}
export function meters(a: GeoPoint, b: GeoPoint) {
  const rad = Math.PI / 180
  const h =
    Math.sin(((b.lat - a.lat) * rad) / 2) ** 2 +
    Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(((b.lon - a.lon) * rad) / 2) ** 2
  return 12742000 * Math.asin(Math.min(1, Math.sqrt(h)))
}
function ring(points: GeoPoint[]) {
  check(Array.isArray(points) && points.length >= 4 && points.every(isGeo), 'Invalid polygon')
  const first = points[0],
    last = points[points.length - 1]
  check(first.lat === last.lat && first.lon === last.lon, 'Polygon rings must be closed')
  return (p: GeoPoint) => {
    let inside = false
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1],
        b = points[i]
      if (
        a.lat > p.lat !== b.lat > p.lat &&
        p.lon < ((b.lon - a.lon) * (p.lat - a.lat)) / (b.lat - a.lat) + a.lon
      )
        inside = !inside
    }
    return inside
  }
}
export function timestamp(value: unknown) {
  if (
    typeof value !== 'string' ||
    !/^\d{4}-\d{2}-\d{2}(?:[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/.test(value)
  )
    return NaN
  return Date.parse(value.length > 10 && !/(?:Z|[+-]\d{2}:?\d{2})$/.test(value) ? value + 'Z' : value)
}
function bounds(range: Bounds<number | bigint | string>, count = false) {
  check(Boolean(object(range)), 'Expected range bounds')
  const entries = Object.entries(range).filter(([, value]) => value != null)
  const dates = typeof entries[0]?.[1] === 'string'
  const tests = entries.map(([op, raw]) => {
    const limit = dates ? timestamp(raw) : raw
    check(
      (finite(limit) || payloadBigInt(limit)) &&
        (!count || (!dates && Number.isSafeInteger(limit) && limit >= 0)),
      'Invalid range bound',
    )
    check(['gt', 'gte', 'lt', 'lte'].includes(op), 'Unknown range operator')
    return (x: number | bigint) =>
      op === 'gt' ? x > limit : op === 'gte' ? x >= limit : op === 'lt' ? x < limit : x <= limit
  })
  return (v: unknown) => {
    const value = dates ? timestamp(v) : v
    return (finite(value) || payloadBigInt(value)) && tests.every((test) => test(value))
  }
}

function identifiers(text: string, joined: boolean) {
  const words: string[] = []
  for (const term of text.match(/[\p{L}\p{N}_]+/gu) ?? []) {
    const parts = term
      .split(/_+|(?<=\p{Ll})(?=\p{Lu})|(?<=\p{Lu})(?=\p{Lu}\p{Ll})|(?<=\p{L})(?=\p{N})|(?<=\p{N})(?=\p{L})/u)
      .filter(Boolean)
    for (const part of parts) words.push(part)
    if (joined && parts.length > 1) words.push(parts.join(''))
  }
  return words
}
export function tokens(text: string, config: Payload, scoring = false) {
  if (config.ascii_folding) text = text.normalize('NFD').replace(/\p{M}/gu, '')
  const raw =
    config.tokenizer === 'code'
      ? identifiers(text, scoring)
      : config.tokenizer === 'whitespace'
        ? text.split(/\s+/u)
        : (text.match(/[\p{L}\p{N}]+/gu) ?? [])
  const items = config.lowercase === false ? raw : raw.map((x) => x.toLowerCase())
  const stop = object(config.stopwords) ? config.stopwords.custom : config.stopwords
  const useEnglish =
    config.stopwords === 'english' ||
    (object(config.stopwords) &&
      Array.isArray(config.stopwords.languages) &&
      config.stopwords.languages.includes('english'))
  const filtered = items.filter(
    (x) =>
      x.length > 0 &&
      x.length >= Number(config.min_token_len ?? 1) &&
      x.length <= Number(config.max_token_len ?? Infinity) &&
      !(useEnglish && english.has(x)) &&
      !(Array.isArray(stop) && stop.includes(x)),
  )
  if (object(config.stemmer) && config.stemmer.type === 'snowball' && config.stemmer.language === 'english')
    return filtered.map(stem)
  return filtered
}
function matchValue(value: unknown): unknown {
  if (payloadBigInt(value)) {
    return Number.isSafeInteger(Number(value)) ? Number(value) : value
  }
  check(typeof value === 'string' || Number.isSafeInteger(value), 'Invalid match value')
  return value
}
function matcher(match: Match, config?: Payload): (v: unknown) => boolean {
  check(Boolean(object(match)) && Object.keys(match).length === 1, 'Expected one match operator')
  if ('value' in match) {
    const x = typeof match.value === 'boolean' ? match.value : matchValue(match.value)
    return (v) => v === x
  }
  if ('any' in match || 'except' in match) {
    const list = 'any' in match ? match.any : match.except
    check(Array.isArray(list), 'Invalid match values')
    const set = new Set(list.map(matchValue))
    return (v) => ('any' in match ? set.has(v) : v !== null && !set.has(v))
  }
  const [op, query] = Object.entries(match)[0]
  check(typeof query === 'string', 'Expected a text value')
  if (op === 'prefix') return (v) => typeof v === 'string' && v.startsWith(query)
  if (op === 'substring') return (v) => typeof v === 'string' && v.includes(query)
  check(['text', 'text_any', 'phrase'].includes(op), 'Invalid match operator')
  if (!config)
    return (v) =>
      typeof v === 'string' &&
      (op === 'text_any' ? query.split(/\s+/).some((t: string) => v.includes(t)) : v.includes(query))
  const terms = tokens(query, config)
  return (v) => {
    if (typeof v !== 'string' || !terms.length) return false
    const words = tokens(v, config)
    if (op === 'phrase') return words.some((_, i) => terms.every((t, j) => t === words[i + j]))
    const has = (t: string) =>
      config.tokenizer === 'prefix' ? words.some((x) => x.startsWith(t)) : words.includes(t)
    return op === 'text_any' ? terms.some(has) : terms.every(has)
  }
}

function field(c: FieldCondition, text: TextConfig): Predicate {
  const parts = path(c.key)
  const tests: ((v: unknown) => boolean)[] = []
  if (c.match != null) tests.push(matcher(c.match, text(c.key)))
  if (c.range != null) tests.push(bounds(c.range))
  if (c.geo_radius != null) {
    const { center, radius } = c.geo_radius
    check(isGeo(center) && finite(radius) && radius >= 0, 'Invalid radius')
    tests.push((v) => isGeo(v) && meters(center, v) < radius)
  }
  if (c.geo_bounding_box != null) {
    const { top_left: a, bottom_right: b } = c.geo_bounding_box
    check(isGeo(a) && isGeo(b) && a.lat >= b.lat, 'Invalid bounding box')
    tests.push(
      (v) =>
        isGeo(v) &&
        v.lat < a.lat &&
        v.lat > b.lat &&
        (a.lon <= b.lon ? v.lon > a.lon && v.lon < b.lon : v.lon > a.lon || v.lon < b.lon),
    )
  }
  if (c.geo_polygon != null) {
    const { exterior, interiors = [] } = c.geo_polygon
    check(Array.isArray(interiors), 'Invalid polygon holes')
    const outer = ring(exterior?.points),
      holes = interiors.map((h) => ring(h?.points))
    tests.push((v) => isGeo(v) && outer(v) && !holes.some((h) => h(v)))
  }
  const count = c.values_count != null ? bounds(c.values_count, true) : undefined
  validate(
    tests.length || count || typeof c.is_empty === 'boolean' || typeof c.is_null === 'boolean',
    'At least one field condition must be specified',
  )
  // A top-level scalar or array can be tested directly. This keeps the common
  // equality filter from constructing a path result array for every candidate.
  if (parts.length === 1 && tests.length === 1 && !count && c.is_empty == null && c.is_null == null) {
    const key = parts[0] as string
    const matches = tests[0]
    return ({ payload }) => {
      if (!Object.hasOwn(payload, key)) {
        return false
      }
      const value = payload[key]
      return Array.isArray(value) ? value.some(matches) : matches(value)
    }
  }
  return (p) => {
    const raw = read(p.payload, parts)
    if (c.is_empty != null && raw.every((x) => x == null || (Array.isArray(x) && !x.length)) === c.is_empty)
      return true
    if (c.is_null != null && raw.flat().includes(null) === c.is_null) return true
    if (
      count &&
      (!raw.length ? count(0) : raw.some((x) => count(Array.isArray(x) ? x.length : x == null ? 0 : 1)))
    )
      return true
    return (
      tests.length > 0 &&
      raw.some((x) =>
        Array.isArray(x) ? x.some((item) => tests.some((f) => f(item))) : tests.some((f) => f(x)),
      )
    )
  }
}
export function condition(c: Condition, text: TextConfig = () => undefined, depth = 0): Predicate {
  check(depth < 32 && Boolean(object(c)), 'Invalid or overly nested condition')
  if ('key' in c) return field(c, text)
  if ('has_id' in c) {
    check(Array.isArray(c.has_id), 'Expected a list of point IDs')
    const ids = new Set(c.has_id.map(pointId))
    return (p) => ids.has(p.id)
  }
  if ('has_vector' in c) {
    check(typeof c.has_vector === 'string', 'Invalid vector name')
    return (p) => Object.hasOwn(p.vectors, c.has_vector)
  }
  if ('slice' in c) {
    const total = integer(c.slice?.total, 'Slice count', 1),
      index = integer(c.slice?.index, 'Slice index')
    if (index >= total) throw new QdrantError(422, 'Slice index must be smaller than total')
    return (p) =>
      Number(
        (typeof p.id === 'string' ? BigInt('0x' + p.id.replaceAll('-', '')) : BigInt(p.id)) % BigInt(total),
      ) === index
  }
  if ('is_empty' in c) return field({ key: c.is_empty?.key, is_empty: true }, text)
  if ('is_null' in c) return field({ key: c.is_null?.key, is_null: true }, text)
  if ('nested' in c) {
    string(c.nested?.key, 'Nested field')
    const parts = path(c.nested.key)
    const prefix = c.nested.key.replace(/\[\]$/, '') + '[].'
    check(Boolean(object(c.nested.filter)), 'Expected nested filter')
    const nested = compile(c.nested.filter, (key) => text(prefix + key), depth + 1)
    return (p) => fields(p.payload, parts).some((x) => object(x) && nested({ ...p, payload: x }))
  }
  return compile(c, text, depth + 1)
}
export function list<T>(value: T | T[] | undefined | null): T[] {
  return value == null ? [] : Array.isArray(value) ? value : [value]
}
export function compile(filter?: Filter, text: TextConfig = () => undefined, depth = 0): Predicate {
  if (filter == null) return () => true
  check(
    depth < 32 &&
      Boolean(object(filter)) &&
      Object.keys(filter).every((k) => ['must', 'must_not', 'should', 'min_should'].includes(k)),
    'Invalid filter',
  )
  const predicates = (cs?: Condition | Condition[]) => list(cs).map((c) => condition(c, text, depth))
  const must = predicates(filter.must),
    not = predicates(filter.must_not),
    should = predicates(filter.should)
  const min = filter.min_should
  if (min != null)
    check(
      Array.isArray(min.conditions) && integer(min.min_count, 'Minimum match count') >= 0,
      'Invalid min_should',
    )
  const optional = predicates(min?.conditions)
  if (must.length === 1 && !not.length && filter.should == null && !min) {
    return must[0]
  }
  return (p) => {
    if (
      !must.every((f) => f(p)) ||
      not.some((f) => f(p)) ||
      (filter.should != null && !should.some((f) => f(p)))
    )
      return false
    if (min && min.min_count > 0) {
      let found = 0
      for (const f of optional) if (f(p) && ++found >= min.min_count) return true
      return false
    }
    return true
  }
}
