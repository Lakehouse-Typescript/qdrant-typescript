import { check, finite, object, own, type StoredPoint } from './core.js'
import { condition, isGeo, meters, timestamp, type TextConfig } from './filter.js'
import { fields, path } from './paths.js'
import type { Condition, Expression, Payload } from './types.js'

type Evaluate = (point: StoredPoint, scores: (number | undefined)[]) => number
const unary = {
  neg: (x: number) => -x,
  abs: Math.abs,
  exp: Math.exp,
  ln: Math.log,
  log10: Math.log10,
  sqrt: Math.sqrt,
  acosh: Math.acosh,
}

export function formula(
  expr: Expression,
  defaults: Payload = {},
  text: TextConfig,
  validate?: (key: string) => void,
): Evaluate {
  check(object(defaults), 'Expected formula defaults')
  function variable(key: string) {
    validate?.(key)
    const parts = path(key)
    return (point: StoredPoint) => fields(point.payload, parts)[0] ?? own(defaults, key)
  }
  function compile(x: Expression, depth: number): Evaluate {
    check(depth <= 48, 'Formula nesting limit exceeded')
    const sub = (child: Expression) => compile(child, depth + 1)
    if (finite(x)) return () => x
    if (typeof x === 'string') {
      const match = /^\$score(?:\[(\d+)\])?$/.exec(x)
      if (match) return (_point, scores) => scores[Number(match[1] ?? 0)] ?? 0
      const get = variable(x)
      return (p) => {
        const value = get(p)
        check(finite(value), 'Expected a number for ' + x + ' in the payload or formula defaults')
        return value
      }
    }
    check(Boolean(object(x)), 'Expected a formula expression')
    if ('sum' in x || 'mult' in x || 'min' in x || 'max' in x) {
      const terms = 'sum' in x ? x.sum : 'mult' in x ? x.mult : 'min' in x ? x.min : x.max
      check(Array.isArray(terms) && terms.length, 'Expected a non-empty expression list')
      const fns = terms.map(sub)
      if ('sum' in x) return (p, s) => fns.reduce((a, f) => a + f(p, s), 0)
      if ('mult' in x) return (p, s) => fns.reduce((a, f) => a * f(p, s), 1)
      const min = 'min' in x
      return (p, s) =>
        fns.reduce((a, f) => (min ? Math.min(a, f(p, s)) : Math.max(a, f(p, s))), min ? Infinity : -Infinity)
    }
    if ('geo_distance' in x) {
      const { origin, to } = x.geo_distance ?? {}
      check(isGeo(origin), 'Invalid geo origin')
      const get = variable(to)
      return (p) => {
        const dest = get(p)
        check(isGeo(dest), 'Expected geo coordinates for ' + to)
        return meters(origin, dest)
      }
    }
    if ('datetime' in x) return () => timestamp(x.datetime) / 1000
    if ('datetime_key' in x) {
      const get = variable(x.datetime_key)
      return (p) => timestamp(get(p)) / 1000
    }
    if ('div' in x) {
      check(!!x.div, 'Expected division parameters')
      const left = sub(x.div.left),
        right = sub(x.div.right)
      return (p, s) => {
        const d = right(p, s)
        return d === 0 ? (x.div.by_zero_default ?? NaN) : left(p, s) / d
      }
    }
    if ('pow' in x) {
      const base = sub(x.pow?.base),
        exponent = sub(x.pow?.exponent)
      return (p, s) => base(p, s) ** exponent(p, s)
    }
    if ('lin_decay' in x || 'exp_decay' in x || 'gauss_decay' in x) {
      const args = 'lin_decay' in x ? x.lin_decay : 'exp_decay' in x ? x.exp_decay : x.gauss_decay
      check(!!args, 'Expected decay parameters')
      const v = sub(args.x),
        target = sub(args.target ?? 0)
      const { scale = 1, midpoint = 0.5 } = args
      check(
        finite(scale) && scale > 0 && finite(midpoint) && midpoint > 0 && midpoint < 1,
        'Invalid decay scale or midpoint',
      )
      return (p, s) => {
        const z = Math.abs(v(p, s) - target(p, s)) / scale
        return 'lin_decay' in x
          ? Math.max(0, 1 - z * (1 - midpoint))
          : midpoint ** ('exp_decay' in x ? z : z * z)
      }
    }
    const [op, child] = Object.entries(x)[0] ?? []
    if (Object.hasOwn(unary, op)) {
      const fn = unary[op as keyof typeof unary],
        f = sub(child)
      return (p, s) => fn(f(p, s))
    }
    const test = condition(x as Condition, text)
    return (p) => Number(test(p))
  }
  const fn = compile(expr, 0)
  return (p, s) => {
    const value = fn(p, s)
    check(finite(value), 'Formula result must be finite')
    return value
  }
}
