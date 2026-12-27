import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { resolve, join } from 'node:path'
import { startServer } from 'qdrant-typescript/server'

const source = process.env.QDRANT_SOURCE
if (!source) throw new Error('Set QDRANT_SOURCE to a local Qdrant v1.21.0 source tree.')
const root = resolve(source)
const schema = resolve(process.env.OPENAPI_FILE ?? join(root, 'docs/redoc/master/openapi.json'))
if (!existsSync(schema)) throw new Error('Set OPENAPI_FILE to the Qdrant REST schema.')
const files = `
alias basic_retrieve_api basic_retrieve_multivec_api batch_update batch_update_multivec
bm25_text_index collection_created_at collection_exists collection_metadata conditional_update
count delete_points discover distance_matrix euclid_dist facets filter filter_has_vector
filter_is_empty filter_min_should filter_slice filter_values_count filter_values_count_missing_field
filtered_delete geo_filter geo_payload_index group k8s_health manhattan_dist match_any_empty
match_except_empty multi_vector multi_vector_unnamed multicollection_reco named_vector_crud
nested_payload_query nesting_nested_payload_query optional_vectors order_by payload_indexing
payload_operations payload_selector phrase_matching prefix_match query query_batch_on_error
query_formula query_full query_indexes query_order_by_adjacent_values query_with_prefetch_scores
recommend recommendation_multivector score_threshold sparse_dense_batch_update sparse_idf
sparse_update sparse_vector_validations substring_match update_mode uuid_ops vector_dimension_validation
collection_update collection_update_multivec sparse_vector_config_update fts sparse_idf_corpus
strict_mode_nested multi_vector_uint8 validation max_named_vectors nested_payload_element_index
nested_payload_indexing root_api bm25 relevance_feedback strictmode
code_tokenizer_ranking cluster optimizations rescoring_strategy
sparse_vector_persistence sparse_vector_large limits
`
  .trim()
  .split(/\s+/)
  .map((name) => 'openapi/test_' + name + '.py')
files.push('openapi/test_stopwords.py::test_custom_stopwords_case_sensitive[rest]')
files.push('openapi/test_snapshot.py::test_full_snapshot_operations')

const server = await startServer({ port: 0 })
try {
  // These tests create and delete named collections. Always give them a fresh in-memory server.
  const command = process.env.PYTHON ?? 'python3'
  const child = spawn(
    command,
    ['-m', 'pytest', '-o', 'addopts=', '-q', '-m', 'not longrunning', '--tb=short', ...files],
    {
      cwd: join(root, 'tests'),
      stdio: 'inherit',
      env: { ...process.env, OPENAPI_FILE: schema, QDRANT_HOST: server.url, QDRANT_HOST_HEADERS: '{}' },
    },
  )
  process.exitCode = await new Promise((resolve, reject) => {
    child.once('error', reject)
    child.once('exit', (code) => resolve(code ?? 1))
  })
} finally {
  await server.close()
}
