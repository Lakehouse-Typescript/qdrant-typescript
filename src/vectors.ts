import { document, embed } from './bm25.js'
import { check, finite, integer, object, own, payload, validate } from './core.js'
import type {
  CollectionConfig,
  Distance,
  InputVector,
  PointVectors,
  SparseVector,
  Vector,
  VectorParams,
  Vectors,
} from './types.js'

export function isDenseConfig(value: CollectionConfig['vectors']): value is VectorParams {
  return object(value) && (typeof value.size === 'number' || typeof value.distance === 'string')
}
export function isSparse(vector: unknown): vector is SparseVector {
  return object(vector) && Array.isArray(vector.indices) && Array.isArray(vector.values)
}
export function multi(v: number[] | number[][]): v is number[][] {
  return Array.isArray(v[0])
}
export function denseParams(config: CollectionConfig, key: string): VectorParams | undefined {
  const spec = config.vectors
  return isDenseConfig(spec) ? (key === '' ? spec : undefined) : spec && own(spec, key)
}
export type Metric = Distance | 'ByteCosine'
export function metric(config: CollectionConfig, key: string): Metric {
  check(typeof key === 'string', 'Invalid vector name')
  const params = denseParams(config, key)
  if (params)
    return params.distance === 'Cosine' && params.datatype === 'uint8' ? 'ByteCosine' : params.distance
  check(config.sparse_vectors && own(config.sparse_vectors, key), 'Not existing vector name error: ' + key)
  return 'Dot'
}
export function smaller(distance: Metric) {
  return distance === 'Euclid' || distance === 'Manhattan'
}

export function validateConfig(config: CollectionConfig) {
  check(Boolean(object(config)), 'Expected a collection configuration')
  if (config.metadata != null) payload(config.metadata)
  if (config.rescoring_strategy != null)
    check(
      ['auto', 'by_shard', 'by_segment'].includes(config.rescoring_strategy),
      'Invalid rescoring strategy',
    )
  for (const [key, value] of Object.entries(config.strict_mode_config ?? {})) {
    if (value == null) continue
    if (
      [
        'enabled',
        'unindexed_filtering_retrieve',
        'unindexed_filtering_update',
        'require_tenant_filter',
        'search_allow_exact',
      ].includes(key)
    )
      check(typeof value === 'boolean', 'Invalid strict mode flag ' + key)
    else if (key === 'search_max_oversampling')
      check(finite(value) && value >= 1, 'Invalid oversampling limit')
    else if (key.startsWith('max_') || key.includes('_max_') || key.endsWith('_rate_limit'))
      check(Number.isSafeInteger(value) && Number(value) >= 0, 'Invalid strict mode limit ' + key)
  }
  const { vectors = {}, sparse_vectors = {} } = config
  check(Boolean(object(vectors) && object(sparse_vectors)), 'Invalid vector configuration')
  const dense = isDenseConfig(vectors) ? { '': vectors } : vectors
  check(
    Object.keys(dense).length + Object.keys(sparse_vectors).length <= 1000,
    'Collection exceeds max_named_vectors (1000)',
  )
  for (const hnsw of [config.hnsw_config, ...Object.values(dense).map((v) => v?.hnsw_config)]) {
    if (hnsw?.m != null) integer(hnsw.m, 'hnsw_config.m')
    if (hnsw?.ef_construct != null)
      validate(
        Number.isSafeInteger(hnsw.ef_construct) && hnsw.ef_construct >= 1,
        'hnsw_config.ef_construct must be positive',
      )
  }
  for (const spec of Object.values(dense)) {
    check(Boolean(object(spec)), 'Invalid vector parameters')
    validate(
      Number.isSafeInteger(spec.size) && spec.size >= 1 && spec.size <= 65536,
      'Vector size must be between 1 and 65536',
    )
    check(['Dot', 'Cosine', 'Euclid', 'Manhattan'].includes(spec.distance), 'Invalid distance metric')
    if (spec.multivector_config != null)
      check(spec.multivector_config.comparator === 'max_sim', 'Expected max_sim comparator')
    if (spec.datatype != null)
      check(['uint8', 'float32', 'float16'].includes(spec.datatype), 'Unknown vector datatype')
  }
  for (const [key, params] of Object.entries(sparse_vectors)) {
    check(key.length, 'Sparse vector name cannot be empty')
    check(
      !Object.hasOwn(dense, key),
      "Dense and sparse vector names must be unique - duplicate found with '" + key + "'",
    )
    check(
      params?.index?.datatype == null ||
        ['float32', 'float16', 'uint8'].includes(String(params.index.datatype)),
      'sparse vectors do not support this datatype',
    )
    check(
      Boolean(object(params)) && ['none', 'idf', 'None', 'Idf'].includes(params.modifier ?? 'none'),
      'Invalid sparse vector parameters',
    )
  }
  check((config.sharding_method ?? 'auto') === 'auto', 'Only automatic sharding is supported')
  if (config.read_fan_out_factor != null) integer(config.read_fan_out_factor, 'read_fan_out_factor', 1)
  if (config.read_fan_out_delay_ms != null) integer(config.read_fan_out_delay_ms, 'read_fan_out_delay_ms')
  for (const field of ['shard_number', 'replication_factor', 'write_consistency_factor'] as const) {
    const value = config[field]
    validate(value !== 0, field + ' must be positive')
    if (value != null) check(value === 1, 'Single-node collections use one shard and one replica')
  }
  for (const obj of [
    config.hnsw_config,
    config.optimizers_config,
    config.wal_config,
    config.metadata,
    config.strict_mode_config,
    config.quantization_config,
  ])
    if (obj != null) check(object(obj), 'Invalid collection parameters')
}

function f32(value: number | bigint): number {
  const n = typeof value === 'bigint' ? Number(value) : value
  validate(finite(n) && Number.isFinite(Math.fround(n)), 'Vectors require finite float32 values')
  return Math.fround(n)
}
type VectorMode = 'write' | 'query' | 'restore'
function denseRow(row: number[], params: VectorParams, mode: VectorMode): number[] {
  check(
    Array.isArray(row) && row.length === params.size,
    'Vector dimension error: expected dim: ' + params.size + ', got ' + row.length,
  )
  return prepareDenseValues(row.map(f32), params, mode)
}

export function prepareMatrixRow(row: number[], params: VectorParams): Vector {
  for (let i = 0; i < row.length; i++) row[i] = f32(row[i])
  const values = prepareDenseValues(row, params, 'write')
  return params.multivector_config ? [values] : values
}

function prepareDenseValues(values: number[], params: VectorParams, mode: VectorMode): number[] {
  if (params.datatype === 'uint8') values = values.map((x) => Math.min(255, Math.max(0, Math.trunc(x))))
  if (params.distance === 'Cosine' && params.datatype !== 'uint8') {
    let norm = 0
    for (const x of values) norm += x * x
    if (mode === 'restore') {
      // Stored components have already been rounded. Renormalizing can shift them by one unit.
      const tolerance = params.datatype === 'float16' ? 0.0011 : 0.00000025
      check(norm === 0 || Math.abs(norm - 1) <= tolerance, 'Expected a normalized cosine vector in snapshot')
    } else if (norm > 0 && Math.abs(norm - 1) > 1.1920929e-7) {
      const scale = 1 / Math.sqrt(norm)
      // Normalization owns this float32 copy, including when the source is a shared view.
      for (let i = 0; i < values.length; i++) values[i] = Math.fround(values[i] * scale)
    }
  }
  if (mode !== 'query' && params.datatype === 'float16') {
    values = values.map((x) => {
      // A binary16 significand has ten fraction bits, including subnormal steps of 2^-24.
      const step = 2 ** Math.max(-24, Math.floor(Math.log2(Math.abs(x))) - 10)
      const units = x / step
      const floor = Math.floor(units)
      const result = step * (units - floor === 0.5 && floor % 2 === 0 ? floor : Math.round(units))
      check(Math.abs(result) <= 65504, 'Float16 overflow')
      return result
    })
  }
  return values
}
export function prepare(config: CollectionConfig, key: string, v: InputVector, mode: VectorMode): Vector {
  const params = denseParams(config, key)
  if (params) {
    if (v instanceof Float32Array) {
      check(
        v.length === params.size,
        'Vector dimension error: expected dim: ' + params.size + ', got ' + v.length,
      )
      const row = new Array<number>(v.length)
      for (let i = 0; i < row.length; i++) row[i] = v[i]
      v = row
    }
    check(Array.isArray(v), 'Expected a dense vector for ' + key)
    if (params.multivector_config) {
      check(v.length > 0, 'Expected at least one subvector')
      return (multi(v) ? v : [v]).map((row) => denseRow(row, params, mode))
    }
    check(!multi(v), 'Expected a single vector')
    return denseRow(v, params, mode)
  }
  metric(config, key)
  if (document(v) && mode !== 'restore') v = embed(v, mode === 'query')
  check(
    isSparse(v) && v.indices.length === v.values.length,
    'Sparse vector indices and values must have equal lengths',
  )
  const indices = v.indices.map((x) => {
    check(integer(x, 'Sparse index') <= 4294967295, 'Sparse index out of range')
    return x
  })
  const values = v.values.map(f32)
  if (indices.every((n, i) => !i || n > indices[i - 1])) return { indices, values }
  const order = indices.map((_, i) => i).sort((a, b) => indices[a] - indices[b])
  check(
    order.every((i, j) => !j || indices[i] !== indices[order[j - 1]]),
    'Sparse vector indices must be unique',
  )
  return { indices: order.map((i) => indices[i]), values: order.map((i) => values[i]) }
}
export function prepareVectors(config: CollectionConfig, input: PointVectors, index = 0) {
  if (input instanceof Float32Array) return { '': prepare(config, '', input, 'write') }
  check(object(input) || Array.isArray(input), 'Expected point vectors')
  const map = Array.isArray(input) || document(input) ? { '': input } : input
  const field = 'points[' + index + '].vector' + (map === input ? '.?' : '')
  for (const v of Object.values(map)) {
    if (isSparse(v)) {
      validate(
        v.indices.length === v.values.length,
        field + '.values: Validation error: must be the same length as indices [{}]',
      )
      validate(
        new Set(v.indices).size === v.indices.length,
        field + '.indices: Validation error: must be unique [{}]',
      )
    } else if (Array.isArray(v)) {
      validate(v.length, field + ': dense vector must not be empty')
      if (multi(v)) {
        for (const row of v) {
          validate(Array.isArray(row) && row.length, field + '.data: all vectors must be non-empty')
          validate(
            row.length === v[0].length,
            field +
              '.data: all vectors must have the same dimension, found vector with dimension ' +
              row.length,
          )
        }
      }
    }
  }
  return Object.fromEntries(Object.entries(map).map(([key, v]) => [key, prepare(config, key, v, 'write')]))
}

// Qdrant serializes each f32 with the shortest decimal that round-trips.
export function displayFloat(n: number) {
  const f = Math.fround(n)
  if (!finite(f)) return n
  if (Number.isInteger(f)) return f
  for (let digits = 1; digits <= 9; digits++) {
    const value = Number(f.toPrecision(digits))
    if (Math.fround(value) === f) return value
  }
  return f
}
function displayVector(v: Vector): Vector {
  if (isSparse(v)) return { indices: v.indices.slice(), values: v.values.map(displayFloat) }
  return multi(v) ? v.map((row) => row.map(displayFloat)) : v.map(displayFloat)
}
export function displayVectors(vectors: Record<string, Vector>): Vectors {
  if (Object.keys(vectors).length === 1 && Object.hasOwn(vectors, '')) return displayVector(vectors[''])
  return Object.fromEntries(Object.entries(vectors).map(([k, v]) => [k, displayVector(v)]))
}

export function denseScore(a: number[], b: number[], distance: Metric): number {
  let total = 0
  if (distance === 'ByteCosine') {
    let aa = 0,
      bb = 0
    for (let i = 0; i < a.length; i++) {
      aa += a[i] * a[i]
      bb += b[i] * b[i]
      total += a[i] * b[i]
    }
    return aa && bb ? total / Math.sqrt(aa * bb) : 0
  }
  if (distance === 'Euclid') {
    for (let i = 0; i < a.length; i++) {
      const delta = a[i] - b[i]
      total += delta * delta
    }
    return Math.sqrt(total)
  }
  if (distance === 'Manhattan') {
    for (let i = 0; i < a.length; i++) total += Math.abs(a[i] - b[i])
    return total
  }
  for (let i = 0; i < a.length; i++) total = Math.fround(total + Math.fround(a[i] * b[i]))
  return total
}
export function score(a: Vector, b: Vector, distance: Metric): number {
  if (isSparse(a) || isSparse(b)) {
    check(isSparse(a) && isSparse(b), 'Expected two sparse vectors')
    let total = 0
    for (let i = 0, j = 0; i < a.indices.length && j < b.indices.length;) {
      if (a.indices[i] === b.indices[j]) total += a.values[i++] * b.values[j++]
      else if (a.indices[i] < b.indices[j]) i++
      else j++
    }
    return total
  }
  if (!multi(a) && !multi(b)) return denseScore(a, b, distance)
  const rows = multi(b) ? b : [b]
  let sum = 0
  for (const row of multi(a) ? a : [a]) {
    let best = smaller(distance) ? Infinity : -Infinity
    for (const other of rows) {
      const s = denseScore(row, other, distance)
      best = smaller(distance) ? Math.min(s, best) : Math.max(s, best)
    }
    sum += distance === 'Euclid' ? best * best : best
  }
  return distance === 'Euclid' ? Math.sqrt(sum) : sum
}
export function average(positive: Vector[], negative: Vector[]): Vector {
  check(positive.length, 'Expected at least one positive example')
  if (Array.isArray(positive[0]) && multi(positive[0])) {
    const result: number[][] = []
    for (const [rows, sign] of [
      [positive, 1],
      [negative, -1],
    ] as const)
      for (const row of rows) {
        check(Array.isArray(row) && multi(row), 'Mismatched example types')
        for (const v of row) result.push(sign > 0 ? v : v.map((x) => -x))
      }
    return result
  }
  const sparse = isSparse(positive[0])
  const values = new Map<number, number>()
  for (const [rows, weight] of [
    [positive, negative.length ? 2 : 1],
    [negative, -1],
  ] as const) {
    for (const row of rows) {
      check(isSparse(row) === sparse, 'Mismatched example types')
      if (isSparse(row))
        row.indices.forEach((k, i) =>
          values.set(k, (values.get(k) ?? 0) + (row.values[i] * weight) / rows.length),
        )
      else {
        check(!multi(row), 'Average vector requires single vectors')
        row.forEach((x, k) => values.set(k, (values.get(k) ?? 0) + (x * weight) / rows.length))
      }
    }
  }
  return sparse ? { indices: [...values.keys()], values: [...values.values()] } : [...values.values()]
}
