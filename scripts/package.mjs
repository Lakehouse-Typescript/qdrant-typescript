import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import { once } from 'node:events'
import {
  copyFileSync,
  existsSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { createInterface } from 'node:readline'

const cwd = mkdtempSync(join(tmpdir(), 'qdrant-package-'))
const run = (cmd, args) =>
  execFileSync(cmd, args, { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] }).trim()
try {
  execFileSync('npm', ['pack', '--silent', '--ignore-scripts', '--pack-destination', cwd])
  const file = readdirSync(cwd).find((name) => name.endsWith('.tgz'))
  assert.ok(file)
  writeFileSync(join(cwd, 'package.json'), JSON.stringify({ private: true, type: 'module' }))
  run('npm', ['install', '--offline', '--omit=dev', '--no-audit', '--no-fund', './' + file])
  const pkg = join(cwd, 'node_modules/qdrant-typescript')
  const manifest = JSON.parse(readFileSync(join(pkg, 'package.json'), 'utf8'))
  assert.equal(Object.keys(manifest.dependencies ?? {}).length, 0)
  for (const name of ['LICENSE', 'NOTICE', 'README.md', 'FEATURES.md', 'dist/index.d.ts', 'dist/server.d.ts'])
    assert.ok(existsSync(join(pkg, name)), name)
  for (const name of ['embedded.ts', 'server.ts', 'hybrid.mjs'])
    copyFileSync(join(pkg, 'examples', name), join(cwd, name))
  writeFileSync(
    join(cwd, 'tsconfig.json'),
    JSON.stringify({
      compilerOptions: {
        module: 'NodeNext',
        target: 'ES2023',
        strict: true,
        noEmit: true,
        types: ['node'],
        typeRoots: [resolve('node_modules/@types')],
      },
      include: ['*.ts'],
    }),
  )
  run(resolve('node_modules/.bin/tsc'), ['--project', 'tsconfig.json'])
  assert.match(run(process.execPath, ['embedded.ts']), /Museum/)
  assert.match(run(process.execPath, ['server.ts']), /Museum/)
  assert.match(run(process.execPath, ['hybrid.mjs']), /Trail guide/)
  for (const alias of Object.keys(manifest.bin)) {
    assert.equal(run(join(cwd, 'node_modules/.bin', alias), ['--version']), manifest.version)
  }
  const child = spawn(join(cwd, 'node_modules/.bin/qdrant-ts'), ['serve', '--memory', '--port', '0'], {
    cwd,
    stdio: ['ignore', 'pipe', 'inherit'],
    env: { ...process.env, QDRANT__SERVICE__HOST: '127.0.0.1', QDRANT__SERVICE__API_KEY: 'package-test' },
  })
  const exited = once(child, 'exit')
  const timer = setTimeout(() => child.kill('SIGKILL'), 15000)
  try {
    const lines = createInterface({ input: child.stdout })
    const { value } = await lines[Symbol.asyncIterator]().next()
    const url = value?.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0]
    assert.ok(url, value)
    const response = await fetch(url + '/collections', { headers: { 'api-key': 'package-test' } })
    assert.deepEqual((await response.json()).result, { collections: [] })
  } finally {
    child.kill('SIGTERM')
    const [code] = await exited
    clearTimeout(timer)
    assert.equal(code, 0)
  }
  console.log(file + ' passed offline installation, declaration, example and CLI checks.')
} finally {
  rmSync(cwd, { recursive: true, force: true })
}
