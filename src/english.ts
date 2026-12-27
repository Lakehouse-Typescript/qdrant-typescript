// English stopword data adapted to a set from Qdrant 1.21.0. See NOTICE.
export const english = new Set(
  `
i me my myself we our ours ourselves you you're you've you'll you'd your yours yourself yourselves
he him his himself she she's her hers herself it it's its itself they them their theirs themselves
what which who whom this that that'll these those am is are was were be been being have has had
having do does did doing a an the and but if or because as until while of at by for with about
against between into through during before after above below to from up down in out on off over
under again further then once here there when where why how all any both each few more most other
some such no nor not only own same so than too very s t can will just don don't should should've now
d ll m o re ve y ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn hasn't
haven haven't isn isn't ma mightn mightn't mustn mustn't needn needn't shan shan't shouldn shouldn't
wasn wasn't weren weren't won won't wouldn wouldn't`
    .trim()
    .split(/\s+/),
)

const exceptions = new Map(
  Object.entries({
    skis: 'ski',
    skies: 'sky',
    dying: 'die',
    lying: 'lie',
    tying: 'tie',
    idly: 'idl',
    gently: 'gentl',
    ugly: 'ugli',
    early: 'earli',
    only: 'onli',
    singly: 'singl',
    sky: 'sky',
    news: 'news',
    howe: 'howe',
    atlas: 'atlas',
    cosmos: 'cosmos',
    bias: 'bias',
    andes: 'andes',
  }),
)
const step2: Record<string, string> = {
  ization: 'ize',
  ational: 'ate',
  fulness: 'ful',
  ousness: 'ous',
  iveness: 'ive',
  tional: 'tion',
  biliti: 'ble',
  lessli: 'less',
  entli: 'ent',
  ation: 'ate',
  alism: 'al',
  aliti: 'al',
  ousli: 'ous',
  iviti: 'ive',
  fulli: 'ful',
  enci: 'ence',
  anci: 'ance',
  abli: 'able',
  izer: 'ize',
  ator: 'ate',
  alli: 'al',
  bli: 'ble',
  ogi: 'og',
  li: '',
}
const step3: Record<string, string> = {
  ational: 'ate',
  tional: 'tion',
  alize: 'al',
  icate: 'ic',
  iciti: 'ic',
  ative: '',
  ical: 'ic',
  ness: '',
  ful: '',
}
const step4 = [
  'ement',
  'ance',
  'ence',
  'able',
  'ible',
  'ment',
  'ant',
  'ent',
  'ism',
  'ate',
  'iti',
  'ous',
  'ive',
  'ize',
  'ion',
  'al',
  'er',
  'ic',
]
const vowel = /[aeiouy]/
function region(word: string, start = 0) {
  const i = word.slice(start).search(/[aeiouy][^aeiouy]/)
  return i < 0 ? word.length : start + i + 2
}
function shortSyllable(word: string) {
  return /[^aeiouy][aeiouy][^aeiouywxY]$/.test(word) || /^[aeiouy][^aeiouy]$/.test(word)
}
// Porter2 uses two fixed regions of the original word to decide which suffixes can be removed.
export function stem(word: string) {
  if (word.length <= 2 || !/^[a-z]+$/.test(word)) return word
  const fixed = exceptions.get(word)
  if (fixed) return fixed
  let w = word.replace(/^y/, 'Y').replace(/([aeiouy])y/g, '$1Y')
  const r1 = w.match(/^(?:gener|commun|arsen)/)?.[0].length ?? region(w)
  const r2 = region(w, r1)
  if (w.endsWith('sses')) w = w.slice(0, -2)
  else if (/(?:ied|ies)$/.test(w)) w = w.slice(0, w.length > 4 ? -2 : -1)
  else if (!/(?:us|ss)$/.test(w) && w.endsWith('s') && vowel.test(w.slice(0, -2))) w = w.slice(0, -1)
  if (/^(?:inning|outing|canning|herring|earring|proceed|exceed|succeed)$/.test(w)) return w
  const ending = w.match(/(?:eedly|ingly|edly|eed|ing|ed)$/)?.[0]
  if (ending) {
    const root = w.slice(0, -ending.length)
    if (ending.startsWith('eed')) {
      if (root.length >= r1) w = root + 'ee'
    } else if (vowel.test(root)) {
      w = root
      if (/(?:at|bl|iz)$/.test(w)) w += 'e'
      else if (/(?:bb|dd|ff|gg|mm|nn|pp|rr|tt)$/.test(w)) w = w.slice(0, -1)
      else if (w.length <= r1 && shortSyllable(w)) w += 'e'
    }
  }
  if (w.length > 2 && /[^aeiouy][yY]$/.test(w)) w = w.slice(0, -1) + 'i'
  for (const table of [step2, step3]) {
    const suffix = Object.keys(table).find((s) => w.endsWith(s))
    if (!suffix) continue
    const root = w.slice(0, -suffix.length)
    if (root.length < r1 || (suffix === 'ative' && root.length < r2)) continue
    if ((suffix === 'ogi' && !root.endsWith('l')) || (suffix === 'li' && !/[cdeghkmnrt]$/.test(root)))
      continue
    w = root + table[suffix]
  }
  const suffix = step4.find((s) => w.endsWith(s))
  if (suffix && w.length - suffix.length >= r2 && (suffix !== 'ion' || /[st]ion$/.test(w)))
    w = w.slice(0, -suffix.length)
  const root = w.slice(0, -1)
  if (
    (w.endsWith('e') && (root.length >= r2 || (root.length >= r1 && !shortSyllable(root)))) ||
    (w.endsWith('ll') && root.length >= r2)
  )
    w = root
  return w.replaceAll('Y', 'y')
}
