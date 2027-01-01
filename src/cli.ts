#!/usr/bin/env node
import { createRequire } from 'node:module'
import { readFileSync, writeFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { openDatabase } from './database.js'
import { startServer } from './server.js'

const { version } = createRequire(import.meta.url)('../package.json') as { version: string }
const invokedName = process.argv[1]?.split(/[\\/]/).pop()
const cliName = invokedName === 'qdrant-typescript' ? invokedName : 'qdrant-ts'

const help = `qdrant-typescript ${version}

Usage:

  ${cliName} [serve] [--data DIR | --memory] [--host ADDRESS] [--port PORT]
  ${cliName} backup FILE [--data DIR] [--collection NAME]
  ${cliName} restore FILE [--data DIR] [--collection NAME] [--overwrite]

  -h, --help     Show this help
  -v, --version  Print the installed version

Example:
  ${cliName} serve --memory --port 6333

The server defaults to 127.0.0.1:6333 and ./data.
Use QDRANT__SERVICE__API_KEY to require an API key.
Set QDRANT__SERVICE__HOST, QDRANT__SERVICE__HTTP_PORT or
QDRANT__STORAGE__STORAGE_PATH to change the defaults.`

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      version: { type: 'boolean', short: 'v' },
      data: { type: 'string' },
      memory: { type: 'boolean' },
      host: { type: 'string' },
      port: { type: 'string', short: 'p' },
      collection: { type: 'string' },
      overwrite: { type: 'boolean' },
    },
  })
  if (values.help) {
    console.log(help)
    return
  }
  if (values.version) {
    console.log(version)
    return
  }
  const [command = 'serve', file] = positionals
  const path = values.data ?? process.env.QDRANT__STORAGE__STORAGE_PATH ?? './data'
  if (command === 'serve') {
    if (file || values.overwrite || values.collection || (values.data && values.memory)) throw new Error(help)
    const port = values.port ?? process.env.QDRANT__SERVICE__HTTP_PORT ?? '6333'
    if (!/^\d+$/.test(port)) throw new Error('Expected a numeric port')
    const server = await startServer({
      path: values.memory ? undefined : path,
      port: Number(port),
      host: values.host ?? process.env.QDRANT__SERVICE__HOST,
      apiKey: process.env.QDRANT__SERVICE__API_KEY,
      onError: (error) => console.error(error instanceof Error ? error.message : 'Request failed'),
    })
    console.log('qdrant-typescript listening on ' + server.url)
    const stop = () => {
      void server.close().catch((error) => {
        console.error(error.message)
        process.exitCode = 1
      })
    }
    process.once('SIGTERM', stop)
    process.once('SIGINT', stop)
    return
  }
  if (
    !file ||
    positionals.length !== 2 ||
    values.memory ||
    values.host ||
    values.port ||
    !['backup', 'restore'].includes(command)
  )
    throw new Error(help)
  const db = openDatabase({ path })
  try {
    if (command === 'backup') {
      writeFileSync(file, db.exportSnapshot(values.collection), { flag: 'wx', mode: 0o600 })
      console.log('Saved ' + file)
    } else {
      db.restoreSnapshot(readFileSync(file), { collection: values.collection, overwrite: values.overwrite })
      console.log('Restored ' + file)
    }
  } finally {
    db.close()
  }
}
main().catch((error) => {
  if (error instanceof Error && 'code' in error && error.code === 'ERR_PARSE_ARGS_UNKNOWN_OPTION') {
    const message = error.message.split('. To specify a positional argument')[0]
    console.error(`${cliName}: ${message}\nRun ${cliName} --help for usage.`)
  } else {
    console.error(error instanceof Error ? error.message : error)
  }
  process.exitCode = 1
})
