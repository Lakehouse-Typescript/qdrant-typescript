import { english, stem } from './english.js'
import { object } from './core.js'
import type { Payload } from './types.js'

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
