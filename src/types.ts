export type PointId = number | bigint | string
export type Payload = Record<string, unknown>
export type Distance = 'Cosine' | 'Dot' | 'Euclid' | 'Manhattan'
export type SparseVector = { indices: number[]; values: number[] }
export type Vector = number[] | number[][] | SparseVector
export type Vectors = Vector | Record<string, Vector>
export interface BM25Document {
  model: 'qdrant/bm25'
  text: string
  options?: Payload & { k?: number; b?: number; avg_len?: number; language?: 'english' | 'none' }
}
/** Packed row-major float32 embeddings, with one vector per point. */
export interface EmbeddingMatrix {
  readonly data: Float32Array
  readonly rows: number
  readonly dimensions: number
}
export type InputVector = Vector | BM25Document | Float32Array
export type VectorColumn = InputVector[] | EmbeddingMatrix
export type PointVectors = InputVector | Record<string, InputVector>
export type VectorInput = PointId | InputVector
export interface HnswConfig extends Payload {
  m?: number
  ef_construct?: number
  payload_m?: number
  full_scan_threshold?: number
  max_indexing_threads?: number
  on_disk?: boolean
  inline_storage?: boolean
}
export interface OptimizersConfig extends Payload {
  deleted_threshold?: number
  vacuum_min_vector_number?: number
  default_segment_number?: number
  max_segment_size?: number | null
  memmap_threshold?: number | null
  indexing_threshold?: number | null
  flush_interval_sec?: number
  max_optimization_threads?: number | 'auto' | null
  prevent_unoptimized?: boolean | null
}
export interface WalConfig extends Payload {
  wal_capacity_mb?: number
  wal_segments_ahead?: number
  wal_retain_closed?: number
}
export interface StrictModeConfig extends Payload {
  enabled?: boolean
  max_query_limit?: number
  max_timeout?: number
  unindexed_filtering_retrieve?: boolean
  unindexed_filtering_update?: boolean
  search_max_hnsw_ef?: number
  search_allow_exact?: boolean
  search_max_oversampling?: number
  upsert_max_batchsize?: number
  search_max_batchsize?: number
  max_collection_vector_size_bytes?: number
  max_collection_payload_size_bytes?: number
  max_points_count?: number
  max_payload_index_count?: number
  read_rate_limit?: number
  write_rate_limit?: number
  filter_max_conditions?: number
  condition_max_size?: number
  require_tenant_filter?: boolean
  sparse_config?: Record<string, { max_length: number }>
  multivector_config?: Record<string, { max_vectors: number }>
}
export interface VectorParams {
  size: number
  distance: Distance
  multivector_config?: { comparator: 'max_sim' }
  on_disk?: boolean
  datatype?: 'float32' | 'uint8' | 'float16'
  hnsw_config?: HnswConfig
  quantization_config?: Payload
}
export interface SparseParams {
  modifier?: 'none' | 'idf' | 'None' | 'Idf'
  index?: Payload
}
export interface CollectionConfig {
  vectors?: VectorParams | Record<string, VectorParams>
  sparse_vectors?: Record<string, SparseParams>
  metadata?: Payload
  on_disk_payload?: boolean
  hnsw_config?: HnswConfig
  optimizers_config?: OptimizersConfig
  wal_config?: WalConfig
  quantization_config?: Payload
  strict_mode_config?: StrictModeConfig
  shard_number?: number
  replication_factor?: number
  write_consistency_factor?: number
  read_fan_out_factor?: number
  read_fan_out_delay_ms?: number
  rescoring_strategy?: 'by_segment' | 'by_shard' | 'auto'
  sharding_method?: 'auto'
}
export type FieldType = 'keyword' | 'integer' | 'float' | 'text' | 'bool' | 'geo' | 'datetime' | 'uuid'
export type FieldSchema = FieldType | ({ type: FieldType } & Payload)
export type GeoPoint = { lon: number; lat: number }
export type Bounds<T = number> = { gt?: T; gte?: T; lt?: T; lte?: T }
export type Match =
  | { value: string | boolean | number | bigint }
  | { any: (string | number | bigint)[] }
  | { except: (string | number | bigint)[] }
  | { text: string }
  | { text_any: string }
  | { phrase: string }
  | { prefix: string }
  | { substring: string }
export interface FieldCondition {
  key: string
  match?: Match
  range?: Bounds<number | bigint | string>
  values_count?: Bounds
  geo_radius?: { center: GeoPoint; radius: number }
  geo_bounding_box?: { top_left: GeoPoint; bottom_right: GeoPoint }
  geo_polygon?: { exterior: { points: GeoPoint[] }; interiors?: { points: GeoPoint[] }[] }
  is_empty?: boolean
  is_null?: boolean
}
export type Condition =
  | FieldCondition
  | Filter
  | { is_empty: { key: string } }
  | { is_null: { key: string } }
  | { slice: { index: number; total: number } }
  | { has_id: PointId[] }
  | { has_vector: string }
  | { nested: { key: string; filter: Filter } }
export interface Filter {
  must?: Condition | Condition[]
  must_not?: Condition | Condition[]
  should?: Condition | Condition[]
  min_should?: { conditions: Condition[]; min_count: number }
}
export type PayloadSelector = boolean | string[] | { include: string[] } | { exclude: string[] }
export interface Projection {
  with_vectors?: boolean | string[]
  with_payload?: PayloadSelector
  with_vector?: boolean | string[]
}
export interface Point {
  id: PointId
  vector: PointVectors
  payload?: Payload | null
}
export interface PointRecord {
  id: PointId
  payload?: Payload
  vector?: Vectors
  order_value?: OrderValue
}
export interface PrefetchScore {
  score: number | null
  prefetch?: (PrefetchScore | null)[]
}
export interface ScoredPoint extends PointRecord {
  score: number
  version: number
  prefetch?: (PrefetchScore | null)[]
}
export interface Upsert {
  points?: Point[]
  batch?: {
    ids: PointId[]
    vectors: VectorColumn | Record<string, VectorColumn>
    payloads?: (Payload | null)[]
  }
  update_mode?: 'upsert' | 'insert_only' | 'update_only'
  update_filter?: Filter
}
/** A rank-two view, with optional offset and strides measured in elements. */
export interface DenseMatrix {
  readonly data:
    Float32Array | Float64Array | Int8Array | Uint8Array | Int16Array | Uint16Array | Int32Array | Uint32Array
  readonly shape: readonly number[]
  readonly strides?: readonly number[]
  readonly offset?: number
}
export interface MatrixUpsert extends Pick<Upsert, 'update_mode' | 'update_filter'> {
  ids: readonly PointId[]
  payloads?: readonly (Payload | null)[]
  vectors: DenseMatrix
  using?: string
}
export interface MatrixQuery extends Omit<QueryRequest, 'query' | 'prefetch' | 'lookup_from'> {
  vectors: DenseMatrix
}
export interface Selector {
  points?: PointId[]
  filter?: Filter
}
export interface SetPayload extends Selector {
  payload: Payload
  key?: string
}
export interface DeletePayload extends Selector {
  keys: string[]
}
export interface DeleteVectors extends Selector {
  vector: string[]
}
export interface UpdateVectors {
  update_filter?: Filter
  points: Pick<Point, 'id' | 'vector'>[]
}
export type Operation =
  | { upsert: Upsert }
  | { delete: Selector }
  | { set_payload: SetPayload }
  | { overwrite_payload: SetPayload }
  | { delete_payload: DeletePayload }
  | { clear_payload: Selector }
  | { update_vectors: UpdateVectors }
  | { delete_vectors: DeleteVectors }
export type UpdateResult = { operation_id: number; status: 'completed' | 'acknowledged' }
export type AliasAction =
  | { create_alias: { alias_name: string; collection_name: string } }
  | { delete_alias: { alias_name: string } }
  | { rename_alias: { old_alias_name: string; new_alias_name: string } }
export type OrderValue = number | bigint
export type OrderBy = string | { key: string; direction?: 'asc' | 'desc'; start_from?: OrderValue | string }
export interface Scroll extends Projection {
  filter?: Filter
  limit?: number
  offset?: PointId | null
  order_by?: OrderBy
}
export type Recommendation = {
  positive?: VectorInput[]
  negative?: VectorInput[]
  strategy?: 'average_vector' | 'best_score' | 'sum_scores'
}
export type ContextPair = { positive: VectorInput; negative: VectorInput }
export type Expression =
  | number
  | string
  | Condition
  | { sum: Expression[] }
  | { mult: Expression[] }
  | { min: Expression[] }
  | { max: Expression[] }
  | { neg: Expression }
  | { abs: Expression }
  | { div: { left: Expression; right: Expression; by_zero_default?: number } }
  | { pow: { base: Expression; exponent: Expression } }
  | { sqrt: Expression }
  | { exp: Expression }
  | { ln: Expression }
  | { log10: Expression }
  | { acosh: Expression }
  | { geo_distance: { origin: GeoPoint; to: string } }
  | { datetime: string }
  | { datetime_key: string }
  | { lin_decay: Decay }
  | { exp_decay: Decay }
  | { gauss_decay: Decay }
export interface Decay {
  x: Expression
  target?: Expression
  scale?: number
  midpoint?: number
}
export interface RelevanceFeedback {
  target: VectorInput
  feedback: { example: VectorInput; score: number }[]
  strategy: { naive: { a: number; b: number; c: number } }
}
export type Query =
  | VectorInput
  | { relevance_feedback: RelevanceFeedback }
  | { nearest: VectorInput; mmr?: { diversity?: number; candidates_limit?: number } }
  | { recommend: Recommendation }
  | { discover: { target: VectorInput; context: ContextPair[] } }
  | { context: ContextPair[] }
  | { fusion: 'rrf' | 'dbsf' }
  | { rrf: { k?: number; weights?: number[] } }
  | { dbsf: { weights?: number[] } }
  | { order_by: OrderBy }
  | { sample: 'random' }
  | { formula: Expression; defaults?: Payload }
  | { text: string | { query: string; scoring?: { bm25?: { k?: number; k1?: number; b?: number } } } }
export interface QueryRequest extends Projection {
  query?: Query | null
  prefetch?: QueryRequest | QueryRequest[]
  using?: string
  filter?: Filter
  lookup_from?: { collection: string; vector?: string }
  params?: {
    idf?: 'global' | { corpus: Filter }
    exact?: boolean
    hnsw_ef?: number
    /** Let dense HNSW traversal use the payload filter when selecting its neighbors. */
    filtered_hnsw?: boolean
    indexed_only?: boolean
    quantization?: Payload
  }
  score_threshold?: number
  limit?: number
  offset?: number
  with_prefetch_scores?: boolean
}
export interface SearchRequest extends Omit<QueryRequest, 'query' | 'prefetch'> {
  vector: number[] | Float32Array | { name: string; vector: Vector | Float32Array }
}
export interface GroupRequest extends QueryRequest {
  group_by: string
  group_size?: number
  with_lookup?: string | ({ collection: string } & Projection)
}
export interface Group {
  id: string | number | bigint
  hits: ScoredPoint[]
  lookup?: PointRecord | null
}
export interface MatrixRequest {
  filter?: Filter
  sample?: number
  limit?: number
  using?: string
}
export interface FacetRequest {
  key: string
  filter?: Filter
  limit?: number
  exact?: boolean
}
export type FacetValue = number | bigint | string | boolean
export interface SnapshotInfo {
  name: string
  creation_time: string
  size: number
  checksum: string
}
