import { check, object } from './core.js'
import type { EmbeddingMatrix, Upsert, VectorColumn } from './types.js'

type Columns = NonNullable<Upsert['batch']>['vectors']

function packed(value: Columns): value is EmbeddingMatrix {
  // These names are also legal vector names in a batch of named columns.
  return !Array.isArray(value) && typeof value.rows === 'number'
}

function column(input: VectorColumn, count: number) {
  if (Array.isArray(input)) {
    check(input.length === count, 'Vectors and IDs must have the same length')
    return (i: number) => input[i]
  }
  check(object(input), 'Expected a vector column')
  const { data, rows, dimensions } = input
  check(rows === count, 'Vectors and IDs must have the same length')
  check(
    data instanceof Float32Array &&
      Number.isSafeInteger(dimensions) &&
      dimensions > 0 &&
      data.length === count * dimensions,
    'Expected a packed float32 embedding matrix matching rows and dimensions',
  )
  return (i: number) => data.subarray(i * dimensions, (i + 1) * dimensions)
}

/** Validate each batch column once, then read aligned vectors by point index. */
export function vectorReader(input: Columns, count: number) {
  if (Array.isArray(input) || packed(input)) return column(input, count)
  const readers = Object.entries(input).map(([key, values]) => [key, column(values, count)] as const)
  return (i: number) => Object.fromEntries(readers.map(([key, read]) => [key, read(i)]))
}
