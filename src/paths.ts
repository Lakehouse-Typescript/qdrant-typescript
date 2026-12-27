import { check, object, own, string, strings, type StoredPoint } from './core.js'
import type { CollectionConfig, Payload, PayloadSelector, PointRecord, Projection } from './types.js'
import { displayVectors, metric } from './vectors.js'

type Step = string | number | null
export type Path = Step[]

export function path(key: string): Path {
  string(key, 'Payload path')
  const parts: Path = []
  const token = /(?:^|\.)([^.\[\]"\s]+|"(?:[^"\\]|\\.)*")|\[(\d*)\]/gy
  for (let i = 0; i < key.length;) {
    const match = token.exec(key)
    check(match && (i !== 0 || match[1] != null), 'Invalid payload path: ' + key)
    const field = match[1]
    if (field == null) parts.push(match[2] === '' ? null : Number(match[2]))
    else if (field.startsWith('"')) {
      try {
        parts.push(JSON.parse(field))
      } catch {
        check(false, 'Invalid quoted key')
      }
    } else parts.push(field)
    i = token.lastIndex
    check(parts.length <= 100, 'Payload path is nested too deeply')
  }
  return parts
}
export function read(data: Payload, parts: Path): unknown[] {
  let values: unknown[] = [data]
  for (const step of parts) {
    const next: unknown[] = []
    for (const v of values) {
      if (typeof step === 'string') {
        if (object(v) && Object.hasOwn(v, step)) next.push(v[step])
      } else if (Array.isArray(v)) {
        if (step === null) for (const item of v) next.push(item)
        else if (step < v.length) next.push(v[step])
      }
    }
    values = next
  }
  return values
}

export function fields(data: Payload, parts: Path): unknown[] {
  return read(data, parts).flat()
}

export function mutateAt(data: Payload, parts: Path, patch?: Payload, overwrite = false) {
  function visit(value: unknown, i: number): void {
    const step = parts[i],
      last = i === parts.length - 1
    if (typeof step === 'string' && object(value)) {
      const child = own(value, step)
      if (last && !patch) {
        delete value[step]
        return
      }
      if (last || (patch && !(object(child) || Array.isArray(child)))) {
        const next = last
          ? { ...(overwrite || !object(child) ? {} : child), ...patch }
          : typeof parts[i + 1] === 'string'
            ? {}
            : []
        Object.defineProperty(value, step, {
          value: next,
          enumerable: true,
          writable: true,
          configurable: true,
        })
      }
      if (!last) visit(own(value, step), i + 1)
    } else if (Array.isArray(value) && typeof step !== 'string') {
      if (last && !patch) {
        if (step === null) value.length = 0
        else value.splice(step, 1)
      } else {
        const apply = (index: number) => {
          if (last) value[index] = { ...(overwrite || !object(value[index]) ? {} : value[index]), ...patch }
          else visit(value[index], i + 1)
        }
        if (step === null) value.forEach((_, index) => apply(index))
        else if (step < value.length) apply(step)
      }
    }
  }
  visit(data, 0)
}

function projectPayload(selector: PayloadSelector): (data: Payload) => Payload {
  if (typeof selector === 'boolean') return (data) => structuredClone(data)
  check(
    Array.isArray(selector) || (object(selector) && 'include' in selector !== 'exclude' in selector),
    'Invalid payload selector',
  )
  const include = Array.isArray(selector) || 'include' in selector
  const keys = Array.isArray(selector)
    ? selector
    : 'include' in selector
      ? selector.include
      : selector.exclude
  strings(keys, 'Payload fields')
  const paths = keys.map(path)
  function select(data: unknown, candidates: Path[]): unknown {
    if (candidates.some((p) => p.length === 0)) return include ? structuredClone(data) : undefined
    if (Array.isArray(data)) {
      const rest = candidates.filter((p) => p[0] === null).map((p) => p.slice(1))
      if (!rest.length) return include ? [] : structuredClone(data)
      return data.map((v) => select(v, rest)).filter((v) => v !== undefined)
    }
    if (object(data)) {
      const entries = Object.entries(data).map(([key, value]) => {
        const next = candidates.filter((p) => p[0] === key).map((p) => p.slice(1))
        return [key, next.length ? select(value, next) : include ? undefined : structuredClone(value)]
      })
      return Object.fromEntries(entries.filter(([, v]) => v !== undefined))
    }
    return include ? undefined : data
  }
  return (data) => select(data, paths) as Payload
}

export function projector(
  config: CollectionConfig,
  options: Projection,
  payloadDefault = false,
  vectorDefault = false,
) {
  const selector = options.with_payload ?? payloadDefault
  const vector = options.with_vector ?? options.with_vectors ?? vectorDefault
  const project = projectPayload(selector)
  if (typeof vector !== 'boolean') {
    strings(vector, 'Vector selector')
    for (const key of vector) metric(config, key)
  }
  return (point: StoredPoint): PointRecord => {
    const result: PointRecord = { id: point.id }
    if (selector) result.payload = project(point.payload)
    if (vector) {
      const vectors =
        vector === true
          ? point.vectors
          : Object.fromEntries(Object.entries(point.vectors).filter(([k]) => vector.includes(k)))
      result.vector = displayVectors(vectors)
    }
    return result
  }
}
