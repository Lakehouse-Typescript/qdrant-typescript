import { createHash, randomUUID } from 'node:crypto'
import { gzipSync, gunzipSync } from 'node:zlib'
import { Collection, type Definition } from './collection.js'
import {
  check,
  integer,
  name,
  object,
  parse,
  payload,
  pointId,
  QdrantError,
  serialize,
  type StoredPoint,
} from './core.js'
import { prepare } from './vectors.js'
import type { Aliases, Catalog, Disk } from './storage.js'
import type { SnapshotInfo } from './types.js'

type Dump = { definition: Definition; points: StoredPoint[] }
type Archive = { format: 'qdrant-typescript/1'; collections: Dump[]; aliases: [string, string][] }
export function checksum(data: Uint8Array) {
  return createHash('sha256').update(data).digest('hex')
}

const maxArchiveBytes = 512 * 1024 * 1024
export function pack(collections: Iterable<Collection>, aliases: Aliases = new Map()) {
  const archive: Archive = {
    format: 'qdrant-typescript/1',
    collections: Array.from(collections, (c) => ({ definition: c.def, points: [...c.points.values()] })),
    aliases: [...aliases],
  }
  const encoded = serialize(archive)
  check(Buffer.byteLength(encoded) <= maxArchiveBytes, 'Snapshot exceeds the 512 MiB uncompressed limit')
  return gzipSync(encoded)
}
export function unpack(data: Uint8Array, target?: string) {
  let value: unknown
  try {
    value = parse(gunzipSync(data, { maxOutputLength: maxArchiveBytes }).toString('utf8'))
  } catch {
    throw new QdrantError(400, 'Invalid compressed snapshot')
  }
  check(
    object(value) &&
      value.format === 'qdrant-typescript/1' &&
      Array.isArray(value.collections) &&
      Array.isArray(value.aliases),
    'Unsupported snapshot format',
  )
  const archive = value as unknown as Archive
  if (target != null) check(archive.collections.length === 1, 'Expected one collection')
  const catalog: Catalog = new Map()
  for (const dump of archive.collections) {
    check(object(dump?.definition) && Array.isArray(dump.points), 'Invalid collection snapshot')
    const def = dump.definition
    if (target != null) def.name = target
    name(def.name)
    check(
      !catalog.has(def.name) && object(def.schema) && typeof def.created === 'string',
      'Invalid collection definition',
    )
    integer(def.version, 'Snapshot version')
    const c = new Collection(def)
    for (const row of dump.points) {
      const id = pointId(row?.id)
      check(
        !c.points.has(id) && object(row.vectors) && integer(row.version, 'Point version') <= def.version,
        'Invalid snapshot point',
      )
      const vectors = Object.fromEntries(
        Object.entries(row.vectors).map(([key, v]) => [key, prepare(c.config, key, v, 'restore')]),
      )
      c.replace(id, { id, vectors, payload: payload(row.payload), version: row.version })
    }
    catalog.set(def.name, c)
  }
  const aliases: Aliases = new Map()
  if (target == null)
    for (const pair of archive.aliases) {
      check(Array.isArray(pair) && pair.length === 2, 'Invalid alias')
      const [key, collection] = pair
      name(key)
      check(catalog.has(collection) && !catalog.has(key) && !aliases.has(key), 'Invalid alias target')
      aliases.set(key, collection)
    }
  return { catalog, aliases }
}

export class Snapshots {
  readonly disk?: Disk
  readonly memory = new Map<string, Map<string, { info: SnapshotInfo; data: Buffer }>>()
  constructor(disk?: Disk) {
    this.disk = disk
  }
  create(scope: string, data: Buffer) {
    const info = {
      name: (scope || 'full') + '-' + randomUUID() + '.snapshot',
      creation_time: new Date().toISOString(),
      size: data.length,
      checksum: checksum(data),
    }
    if (this.disk) this.disk.addSnapshot(scope, info, data)
    else {
      if (!this.memory.has(scope)) this.memory.set(scope, new Map())
      this.memory.get(scope)!.set(info.name, { info, data })
    }
    return { ...info }
  }
  list(scope: string): SnapshotInfo[] {
    if (this.disk) return this.disk.listSnapshots(scope)
    return Array.from(this.memory.get(scope)?.values() ?? [], (v) => ({ ...v.info }))
  }
  read(scope: string, key: string) {
    const bytes = this.disk ? this.disk.readSnapshot(scope, key) : this.memory.get(scope)?.get(key)?.data
    if (!bytes) throw new QdrantError(404, 'Snapshot not found')
    return Buffer.from(bytes)
  }
  delete(scope: string, key: string) {
    const removed = this.disk ? this.disk.removeSnapshot(scope, key) : this.memory.get(scope)?.delete(key)
    if (!removed) throw new QdrantError(404, 'Snapshot not found')
    return true
  }
}
