import { check, integer } from './core.js'
import type { CollectionConfig, DenseMatrix } from './types.js'
import { denseParams } from './vectors.js'

/** Read logical rows from the supplied typed view. Offsets are relative to data, not its backing buffer. */
export function matrixRows(config: CollectionConfig, key: string, input: DenseMatrix) {
  check(typeof key === 'string', 'Invalid vector name')
  const params = denseParams(config, key)
  check(params, 'Expected a dense vector configuration for ' + key)
  check(input && typeof input === 'object', 'Expected a dense matrix')
  // Tensor.data may be a getter that takes a snapshot. Read it exactly once.
  const { shape, strides, offset = 0, data } = input
  check(
    ArrayBuffer.isView(data) &&
      !(data instanceof DataView) &&
      !(data instanceof BigInt64Array) &&
      !(data instanceof BigUint64Array),
    'Expected a numeric typed array for matrix data',
  )
  check(Array.isArray(shape) && shape.length === 2, 'Expected a rank-two matrix')
  const count = integer(shape[0], 'Matrix row count')
  const width = integer(shape[1], 'Matrix width', 1)
  check(count <= 0xffffffff, 'Matrix has too many rows')
  check(width === params.size, 'Vector dimension error: expected dim: ' + params.size + ', got ' + width)
  integer(offset, 'Matrix offset')
  check(strides === undefined || (Array.isArray(strides) && strides.length === 2), 'Expected two strides')
  const [step, lane] = strides ?? [width, 1]
  check(Number.isSafeInteger(step) && Number.isSafeInteger(lane), 'Expected integer matrix strides')
  const lastRow = (count - 1) * step
  const lastColumn = (width - 1) * lane
  check(
    offset <= data.length &&
      (!count ||
        (offset + Math.min(0, lastRow) + Math.min(0, lastColumn) >= 0 &&
          offset + Math.max(0, lastRow) + Math.max(0, lastColumn) < data.length)),
    'Matrix view exceeds its typed array',
  )
  return {
    count,
    params,
    row(index: number, values: number[] = new Array(width)) {
      let at = offset + index * step
      for (let j = 0; j < width; j++, at += lane) values[j] = data[at]
      return values
    },
  }
}
