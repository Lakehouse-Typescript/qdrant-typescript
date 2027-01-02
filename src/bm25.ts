import { check, finite, object } from './core.js'
import { tokens } from './tokenize.js'
import type { BM25Document, SparseVector } from './types.js'

// Sparse BM25 token IDs use the absolute signed MurmurHash3 x86_32 value, seed zero.
function tokenId(term: string) {
  const bytes = Buffer.from(term)
  let hash = 0
  const mix = (word: number) => {
    const x = Math.imul(word, 0xcc9e2d51)
    return Math.imul((x << 15) | (x >>> 17), 0x1b873593)
  }
  let i = 0
  for (; i + 4 <= bytes.length; i += 4) {
    hash ^= mix(bytes.readInt32LE(i))
    hash = (Math.imul((hash << 13) | (hash >>> 19), 5) + 0xe6546b64) | 0
  }
  let tail = 0
  for (let j = i; j < bytes.length; j++) tail |= bytes[j] << (8 * (j - i))
  hash ^= mix(tail) ^ bytes.length
  hash = Math.imul(hash ^ (hash >>> 16), 0x85ebca6b)
  hash = Math.imul(hash ^ (hash >>> 13), 0xc2b2ae35)
  return Math.abs(hash ^ (hash >>> 16))
}
export function document(value: unknown): value is BM25Document {
  return object(value) && typeof value.model === 'string'
}
export function embed(input: BM25Document, query: boolean): SparseVector {
  check(
    input.model.toLowerCase() === 'qdrant/bm25' && typeof input.text === 'string',
    'Expected a qdrant/bm25 text document',
  )
  const options = input.options ?? {}
  const { k = 1.2, b = 0.75, avg_len = 256, language = 'english' } = options
  check(
    finite(k) && k >= 0 && finite(b) && b >= 0 && b <= 1 && finite(avg_len) && avg_len > 0,
    'Invalid BM25 parameters',
  )
  check(language === 'english' || language === 'none', 'BM25 language must be english or none')
  const words = tokens(input.text, {
    ...options,
    stopwords: options.stopwords ?? language,
    stemmer: options.stemmer ?? (language === 'english' ? { type: 'snowball', language } : undefined),
  })
  const freq = new Map<number, number>()
  for (const word of words) {
    const id = tokenId(word)
    freq.set(id, (freq.get(id) ?? 0) + 1)
  }
  const indices = [...freq.keys()].sort((a, b) => a - b)
  const scale = k * (1 - b + (b * words.length) / avg_len)
  const values = indices.map((id) => {
    const n = freq.get(id)!
    return query ? 1 : Math.fround((n * (k + 1)) / (n + scale))
  })
  return { indices, values }
}
