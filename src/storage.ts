import { mkdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import type { DatabaseSync } from 'node:sqlite'
import { Collection, type Definition } from './collection.js'
import { check, parse, serialize, type StoredPoint } from './core.js'
import type { Changes } from './mutations.js'
import type { SnapshotInfo } from './types.js'

export type Catalog = Map<string, Collection>
export type Aliases = Map<string, string>

// SQLite owns the process lock and crash recovery. Search and indexing stay in memory.
export class Disk {
  readonly db: DatabaseSync
  constructor(dir: string) {
    mkdirSync(dir, { recursive: true, mode: 0o700 })
    const { DatabaseSync } = createRequire(import.meta.url)('node:sqlite') as typeof import('node:sqlite')
    this.db = new DatabaseSync(join(dir, 'qdrant.sqlite'))
    try {
      this.db.exec('PRAGMA locking_mode=EXCLUSIVE; PRAGMA synchronous=FULL; BEGIN EXCLUSIVE;')
      const version = this.db.prepare('PRAGMA user_version').get()?.user_version
      check(version === 0 || version === 1, 'Unsupported database format')
      this.db.exec(`
        CREATE TABLE IF NOT EXISTS collections(name TEXT PRIMARY KEY, definition TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS points(
          collection TEXT REFERENCES collections(name) ON DELETE CASCADE,
          id TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(collection,id)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS aliases(name TEXT PRIMARY KEY, collection TEXT REFERENCES collections(name) ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS snapshots(scope TEXT, name TEXT, info TEXT NOT NULL, data BLOB NOT NULL, PRIMARY KEY(scope,name));
        PRAGMA user_version=1;
        COMMIT;
      `)
    } catch (e) {
      this.db.close()
      if (e instanceof Error && e.message.includes('database is locked'))
        throw new Error('Data directory is already open: ' + dir, { cause: e })
      throw e
    }
  }
  load(catalog: Catalog, aliases: Aliases) {
    for (const row of this.db.prepare('SELECT definition FROM collections').iterate()) {
      const def = parse(String(row.definition)) as Definition
      catalog.set(def.name, new Collection(def))
    }
    for (const row of this.db.prepare('SELECT collection,data FROM points').iterate()) {
      const p = parse(String(row.data)) as StoredPoint
      catalog.get(String(row.collection))!.replace(p.id, p)
    }
    for (const row of this.db.prepare('SELECT name,collection FROM aliases').iterate())
      aliases.set(String(row.name), String(row.collection))
  }
  transaction(run: () => void) {
    this.db.exec('BEGIN IMMEDIATE')
    try {
      run()
      this.db.exec('COMMIT')
    } catch (e) {
      try {
        this.db.exec('ROLLBACK')
      } catch {
        /* SQLite may already have rolled back on an I/O error. */
      }
      throw e
    }
  }
  write(def: Definition, changes?: Changes, replaceAll?: Iterable<StoredPoint>) {
    this.transaction(() => {
      this.db
        .prepare(
          'INSERT INTO collections VALUES(?,?) ON CONFLICT(name) DO UPDATE SET definition=excluded.definition',
        )
        .run(def.name, serialize(def))
      const put = this.db.prepare('INSERT OR REPLACE INTO points VALUES(?,?,?)')
      const remove = this.db.prepare('DELETE FROM points WHERE collection=? AND id=?')
      if (replaceAll) {
        this.db.prepare('DELETE FROM points WHERE collection=?').run(def.name)
        for (const p of replaceAll) put.run(def.name, String(p.id), serialize(p))
      }
      if (changes)
        for (const [id, p] of changes) {
          if (p) put.run(def.name, String(id), serialize(p))
          else remove.run(def.name, String(id))
        }
    })
  }
  restore(catalog: Catalog, aliases: Aliases) {
    this.transaction(() => {
      this.db.exec('DELETE FROM collections')
      const add = this.db.prepare('INSERT INTO collections VALUES(?,?)')
      const put = this.db.prepare('INSERT INTO points VALUES(?,?,?)')
      for (const [key, c] of catalog) {
        add.run(key, serialize(c.def))
        for (const p of c.points.values()) put.run(key, String(p.id), serialize(p))
      }
      const alias = this.db.prepare('INSERT INTO aliases VALUES(?,?)')
      for (const [key, collection] of aliases) alias.run(key, collection)
    })
  }
  drop(name: string) {
    this.db.prepare('DELETE FROM collections WHERE name=?').run(name)
  }
  setAliases(aliases: Aliases) {
    this.transaction(() => {
      this.db.exec('DELETE FROM aliases')
      const insert = this.db.prepare('INSERT INTO aliases VALUES(?,?)')
      for (const [key, name] of aliases) insert.run(key, name)
    })
  }
  addSnapshot(scope: string, info: SnapshotInfo, data: Buffer) {
    this.db.prepare('INSERT INTO snapshots VALUES(?,?,?,?)').run(scope, info.name, serialize(info), data)
  }
  listSnapshots(scope: string) {
    return this.db
      .prepare('SELECT info FROM snapshots WHERE scope=? ORDER BY rowid')
      .all(scope)
      .map((row) => parse(String(row.info)) as SnapshotInfo)
  }
  readSnapshot(scope: string, name: string) {
    const row = this.db.prepare('SELECT data FROM snapshots WHERE scope=? AND name=?').get(scope, name)
    return row ? Buffer.from(row.data as Uint8Array) : undefined
  }
  removeSnapshot(scope: string, name: string) {
    return !!this.db.prepare('DELETE FROM snapshots WHERE scope=? AND name=?').run(scope, name).changes
  }
  close() {
    this.db.close()
  }
}
