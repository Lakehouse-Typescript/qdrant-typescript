import { check, finite, integer, payloadInteger, validate, string, type StoredPoint } from './core.js'
import { isGeo, timestamp, tokens } from './filter.js'
import { fields, path, type Path } from './paths.js'
import type { CollectionConfig, FacetValue, FieldSchema, FieldType, Payload, PointId } from './types.js'

export type Postings<T> = Map<T, Set<PointId>>
export function update<T>(index: Postings<T>, key: T, id: PointId, add: boolean) {
  let ids = index.get(key)
  if (add) {
    if (!ids) {
      ids = new Set()
      index.set(key, ids)
    }
    ids.add(id)
  } else if (ids) {
    ids.delete(id)
    if (!ids.size) index.delete(key)
  }
}

export interface Definition {
  segment: string
  name: string
  config: CollectionConfig
  schema: Record<string, FieldSchema>
  version: number
  created: string
}
export function accepts(type: FieldType, v: unknown) {
  switch (type) {
    case 'integer':
      return payloadInteger(v)
    case 'float':
      return finite(v)
    case 'bool':
      return typeof v === 'boolean'
    case 'geo':
      return isGeo(v)
    case 'datetime':
      return finite(timestamp(v))
    case 'uuid':
      return typeof v === 'string' && /^[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12}$/i.test(v)
    default:
      return typeof v === 'string'
  }
}
export class FieldIndex {
  readonly type: FieldType
  readonly params: Payload
  readonly parts: Path
  readonly postings: Postings<FacetValue> = new Map()
  readonly lengths = new Map<PointId, number>()
  readonly frequencies = new Map<PointId, Map<string, number>>()
  totalLength = 0
  points = 0

  constructor(key: string, schema: FieldSchema) {
    this.parts = path(key)
    this.type = typeof schema === 'string' ? schema : schema?.type
    check(
      ['integer', 'float', 'bool', 'text', 'keyword', 'uuid', 'geo', 'datetime'].includes(this.type),
      'Unknown payload index type',
    )
    this.params = typeof schema === 'string' ? {} : { ...schema }
    if (this.params.nested != null) {
      string(this.params.nested, 'Nested field')
      const nested = this.params.nested.replace(/\[\]$/, '') + '[]'
      check(
        !this.params.is_tenant &&
          key.startsWith(nested + '.') &&
          this.parts.filter((s) => s === null).length === 1,
        'Invalid nested index',
      )
      this.params.nested = nested
    }
    validate(
      this.type !== 'integer' || this.params.range !== false || this.params.lookup !== false,
      "Validation error: the 'lookup' and 'range' capabilities can't be both disabled",
    )
    if (this.type === 'text') {
      const opts = this.params
      check(
        ['word', 'whitespace', 'prefix', 'multilingual', 'code'].includes(String(opts.tokenizer ?? 'word')),
        'Unsupported tokenizer',
      )
      for (const k of ['min_token_len', 'max_token_len'])
        if (opts[k] != null) integer(opts[k] as number, k, 1)
    }
  }
  update(point: StoredPoint, add: boolean) {
    const values = fields(point.payload, this.parts).filter((v) => accepts(this.type, v))
    if (!values.length) return
    this.points += add ? 1 : -1
    const id = point.id
    if (this.type === 'text') {
      if (add) {
        const words = values.flatMap((v) => tokens(v as string, this.params, true))
        const freq = new Map<string, number>()
        for (const word of words) freq.set(word, (freq.get(word) ?? 0) + 1)
        this.frequencies.set(id, freq)
        this.totalLength += words.length
        this.lengths.set(id, words.length)
        for (const term of freq.keys()) update(this.postings, term, id, true)
      } else {
        for (const term of this.frequencies.get(id)?.keys() ?? []) update(this.postings, term, id, false)
        this.totalLength -= this.lengths.get(id) ?? 0
        this.lengths.delete(id)
        this.frequencies.delete(id)
      }
    } else if (this.type !== 'geo') {
      for (const value of new Set(values)) update(this.postings, value as FacetValue, id, add)
    }
  }
  bm25(query: string, k1 = 1.2, b = 0.75) {
    check(this.type === 'text' && this.params.scoring, 'The selected text index does not score')
    validate(
      typeof query === 'string' && finite(k1) && k1 >= 0 && finite(b) && b >= 0 && b <= 1,
      'Invalid BM25 parameters',
    )
    const scores = new Map<PointId, number>()
    const avg = this.totalLength / this.points
    for (const term of tokens(query, this.params, true)) {
      const docs = this.postings.get(term)
      if (!docs) continue
      const idf = Math.log(1 + (this.points - docs.size + 0.5) / (docs.size + 0.5))
      for (const id of docs) {
        const tf = this.frequencies.get(id)!.get(term)!
        const norm = 1 - b + (b * this.lengths.get(id)!) / avg
        scores.set(id, (scores.get(id) ?? 0) + (idf * tf * (k1 + 1)) / (tf + k1 * norm))
      }
    }
    return scores
  }
}
