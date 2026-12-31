import type { Payload, PointId, Vector } from './types.js'

export interface StoredPoint {
  id: PointId
  vectors: Record<string, Vector>
  payload: Payload
  version: number
}

export class QdrantError extends Error {
  readonly status: number
  readonly pointId?: PointId
  constructor(status: number, message: string, pointId?: PointId) {
    super(message)
    this.name = 'QdrantError'
    this.status = status
    this.pointId = pointId
  }
}

export function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new QdrantError(400, 'Wrong input: ' + message)
}
export function validate(condition: unknown, message: string): asserts condition {
  if (!condition) throw new QdrantError(422, 'Validation error in JSON body: [' + message + ']')
}
export function missing(id: PointId): never {
  throw new QdrantError(404, 'Not found: No point with id ' + id + ' found', id)
}
export function object(value: unknown): value is Payload {
  return (
    value !== null &&
    typeof value === 'object' &&
    !Array.isArray(value) &&
    (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null)
  )
}
export function own<T>(map: Record<string, T>, key: string): T | undefined {
  return Object.hasOwn(map, key) ? map[key] : undefined
}
export function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}
export function integer(n: number, label: string, min = 0): number {
  check(Number.isSafeInteger(n) && n >= min, label + ' must be an integer >= ' + min)
  return n
}
export function string(value: unknown, label: string): asserts value is string {
  check(typeof value === 'string' && value.length > 0, label + ' must be a non-empty string')
}
export function strings(values: unknown, label: string): asserts values is string[] {
  check(
    Array.isArray(values) && values.every((x) => typeof x === 'string'),
    label + ' must be a list of strings',
  )
}
export function name(value: unknown): asserts value is string {
  string(value, 'Name')
  check(
    Buffer.byteLength(value) <= 255 && !/[\\/\x00-\x1F]/.test(value) && value !== '.' && value !== '..',
    'Invalid name',
  )
}
export function pointId(value: PointId): PointId {
  if (typeof value === 'number') return integer(value, 'Point ID')
  if (typeof value === 'bigint') {
    check(value >= 0n && value <= 18446744073709551615n, 'Point ID must fit in uint64')
    return value <= Number.MAX_SAFE_INTEGER ? Number(value) : value
  }
  check(
    typeof value === 'string' && /^(?:[\da-f]{32}|[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12})$/i.test(value),
    'Expected an unsigned integer or UUID point ID',
  )
  const hex = value.toLowerCase().replaceAll('-', '')
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-')
}
export function pathId(value: string): PointId {
  return pointId(/^\d{1,20}$/.test(value) ? BigInt(value) : value)
}
export function compareId(a: PointId, b: PointId): number {
  if (typeof a === 'string' && typeof b !== 'string') return 1
  if (typeof b === 'string' && typeof a !== 'string') return -1
  return a < b ? -1 : a > b ? 1 : 0
}

// A bare JSON integer outside the safe range has at least 16 digits. Quoted IDs and
// fractional coordinates can stay on the native path without a reviver for each scalar.
const wideInteger = /(?:^|[:,[\s])-?\d{16,}(?=[,\]}\s]|$)/

export function parse(text: string): unknown {
  if (!wideInteger.test(text)) {
    return JSON.parse(text)
  }
  return JSON.parse(text, (_key, value, context?: { source?: string }) => {
    if (
      typeof value === 'number' &&
      !Number.isSafeInteger(value) &&
      context?.source &&
      /^-?\d+$/.test(context.source)
    ) {
      check(context.source.length <= 21, 'Integer out of range')
      return BigInt(context.source)
    }
    return value
  })
}
export function serialize(value: unknown): string {
  const { rawJSON } = JSON as JSON & { rawJSON: (s: string) => unknown }
  return JSON.stringify(value, (_key, x) => {
    if (typeof x === 'bigint') return rawJSON(String(x))
    // Keep large floating-point coordinates distinct from exact integer IDs on reload.
    if (typeof x === 'number' && Math.abs(x) > Number.MAX_SAFE_INTEGER && Number.isInteger(x))
      return rawJSON(x.toExponential())
    return x
  })
}
export function payloadBigInt(value: unknown): value is bigint {
  return typeof value === 'bigint' && value >= -9223372036854775808n && value <= 18446744073709551615n
}
export function payloadInteger(value: unknown): value is number | bigint {
  return Number.isSafeInteger(value) || payloadBigInt(value)
}

// Payloads use numbers in the safe range. Predicates and posting lists must use the same keys.
export function normalizeBigInt(value: bigint) {
  return value >= Number.MIN_SAFE_INTEGER && value <= Number.MAX_SAFE_INTEGER ? Number(value) : value
}

export function payload(value: unknown, baseDepth = 0): Payload {
  check(object(value), 'Expected a payload object')
  let smallBigInt = false
  const visit = (v: unknown, depth: number): void => {
    check(depth < 100 || !(object(v) || Array.isArray(v)), 'Payload is nested too deeply')
    if (v === null || typeof v === 'string' || typeof v === 'boolean' || finite(v)) return
    if (typeof v === 'bigint') {
      check(payloadBigInt(v), 'Integer out of range')
      if (typeof normalizeBigInt(v) === 'number') {
        smallBigInt = true
      }
      return
    }
    check(Array.isArray(v) || object(v), 'Expected JSON payload values')
    for (const item of Object.values(v)) visit(item, depth + 1)
  }
  visit(value, baseDepth)
  // The HTTP and storage readers both return safe integers as numbers. Give an
  // embedded write the same representation before building its field indexes.
  return smallBigInt ? (parse(serialize(value)) as Payload) : structuredClone(value)
}
