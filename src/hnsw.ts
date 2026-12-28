import { check, integer } from './core.js'
import type { PointId } from './types.js'
import { denseScore, smaller, type Metric } from './vectors.js'

interface Vertex {
  id: PointId
  vector: number[]
  layers: Neighbor[][]
  visited: number
}
interface Neighbor {
  node: Vertex
  cost: number
}

// Frontier ordered by the distance to the query. Lower cost is always better.
class Frontier {
  items: Neighbor[] = []
  push(item: Neighbor) {
    const heap = this.items
    let i = heap.length
    while (i) {
      const parent = (i - 1) >> 1
      if (heap[parent].cost <= item.cost) break
      heap[i] = heap[parent]
      i = parent
    }
    heap[i] = item
  }
  pop() {
    const heap = this.items
    const first = heap[0]
    const item = heap.pop()!
    if (heap.length) {
      let i = 0
      while (2 * i + 1 < heap.length) {
        let j = 2 * i + 1
        if (j + 1 < heap.length && heap[j + 1].cost < heap[j].cost) j++
        if (heap[j].cost >= item.cost) break
        heap[i] = heap[j]
        i = j
      }
      heap[i] = item
    }
    return first
  }
}

function include(neighbors: Neighbor[], item: Neighbor, capacity: number) {
  if (neighbors.length >= capacity && item.cost >= neighbors[neighbors.length - 1].cost) return false
  let lo = 0,
    hi = neighbors.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (neighbors[mid].cost <= item.cost) lo = mid + 1
    else hi = mid
  }
  neighbors.splice(lo, 0, item)
  if (neighbors.length > capacity) neighbors.pop()
  return true
}

// Immutable between builds. Searches run synchronously, so an epoch replaces a visited set per layer.
export class Hnsw {
  #entry?: Vertex
  #epoch = 0
  #random = 0x36d71b1f
  readonly m: number
  readonly ef: number
  readonly distance: Metric
  readonly sign: number
  count = 0

  constructor(distance: Metric, m: number, ef: number) {
    this.distance = distance
    this.sign = smaller(distance) ? 1 : -1
    this.m = integer(m, 'HNSW m', 2)
    this.ef = Math.max(m, integer(ef, 'HNSW ef_construct', 1))
    check(m <= 256 && ef <= 10000, 'HNSW construction parameters exceed supported bounds')
  }
  #cost(a: number[], b: number[]) {
    if (this.sign < 0 && this.distance !== 'ByteCosine') {
      // Use independent accumulators while traversing. Final candidates are rescored in float32.
      let x = 0,
        y = 0,
        z = 0,
        w = 0,
        i = 0
      for (; i + 3 < a.length; i += 4) {
        x += a[i] * b[i]
        y += a[i + 1] * b[i + 1]
        z += a[i + 2] * b[i + 2]
        w += a[i + 3] * b[i + 3]
      }
      for (; i < a.length; i++) x += a[i] * b[i]
      return -(x + y + z + w)
    }
    return this.sign * denseScore(a, b, this.distance)
  }
  #descend(query: number[], entry: Vertex, stop: number) {
    let node = entry,
      cost = this.#cost(node.vector, query)
    for (let level = entry.layers.length - 1; level > stop; level--) {
      let changed = true
      while (changed) {
        changed = false
        for (const edge of node.layers[level]) {
          const next = this.#cost(edge.node.vector, query)
          if (next < cost) {
            cost = next
            node = edge.node
            changed = true
          }
        }
      }
    }
    return node
  }
  #layer(query: number[], entry: Vertex, level: number, ef: number, accepts?: (id: PointId) => boolean) {
    const epoch = ++this.#epoch
    const queue = new Frontier()
    const start = { node: entry, cost: this.#cost(entry.vector, query) }
    const best = !accepts || accepts(entry.id) ? [start] : []
    entry.visited = epoch
    queue.push(start)
    let expanded = 0
    while (queue.items.length) {
      const next = queue.pop()
      if (best.length === ef && next.cost > best[ef - 1].cost) break
      // A selective filter can leave the beam open indefinitely. Hand the
      // request back to exact scoring after a bounded number of expansions.
      if (accepts && ++expanded > 4 * ef) return []
      for (const { node } of next.node.layers[level]) {
        if (node.visited === epoch) continue
        node.visited = epoch
        const item = { node, cost: this.#cost(node.vector, query) }
        // Ineligible vertices still connect matching neighborhoods.
        if (accepts && !accepts(node.id)) {
          if (best.length < ef || item.cost < best[ef - 1].cost) queue.push(item)
        } else if (include(best, item, ef)) queue.push(item)
      }
    }
    return best
  }
  add(id: PointId, vector: number[]) {
    this.#random = (Math.imul(1664525, this.#random) + 1013904223) >>> 0
    const level = Math.floor(-Math.log((this.#random + 1) / 2 ** 32) / Math.log(this.m))
    const node: Vertex = { id, vector, layers: Array.from({ length: level + 1 }, () => []), visited: 0 }
    const entry = this.#entry
    this.count++
    if (!entry) {
      this.#entry = node
      return
    }
    let closest = this.#descend(vector, entry, level)
    for (let i = Math.min(level, entry.layers.length - 1); i >= 0; i--) {
      const best = this.#layer(vector, closest, i, this.ef)
      const selected = node.layers[i]
      for (const candidate of best) {
        // Prefer different directions so one dense neighborhood cannot take every edge.
        if (selected.some((edge) => this.#cost(candidate.node.vector, edge.node.vector) < candidate.cost))
          continue
        selected.push(candidate)
        if (selected.length === this.m) break
      }
      for (const edge of selected)
        include(edge.node.layers[i], { node, cost: edge.cost }, i === 0 ? this.m * 2 : this.m)
      closest = best[0].node
    }
    if (level >= entry.layers.length) this.#entry = node
  }
  search(vector: number[], ef: number, accepts?: (id: PointId) => boolean) {
    if (!this.#entry) return new Set<PointId>()
    const entry = this.#descend(vector, this.#entry, 0)
    return new Set(this.#layer(vector, entry, 0, ef, accepts).map((x) => x.node.id))
  }
}
