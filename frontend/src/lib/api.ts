export type Bucket = 'known' | 'unknown' | 'noise' | 'ambiguous'

export interface Ranked { label: string; prob: number }
export interface ModalityPrediction {
  modality: 'image' | 'audio'
  backend: string
  error: string | null
  top: string | null
  top_prob: number
  ranked: Ranked[]
  bbox?: number[] | null
  attention?: string
  latency_ms: number
}
export interface Band { id: string; label: string; lo: number; hi: number; kind: 'bio' | 'noise'; activity: number; energy_share: number }
export interface AudioSignal {
  snr_db: number; quality: number; dominant_hz: number; bands: Band[]; bio_activity: number
  flatness: number; modulation: number; noise_guess: string | null; duration_s: number
  centroid_hz?: number; harmonic_ratio?: number
}
export interface ImageSignal {
  quality: number; night: boolean; issues: string[]; sharpness: number; brightness: number
  blur_variance: number; saturation: number; width: number; height: number
}
export interface SpeciesInfo {
  id: string; common: string; scientific: string; taxon: string; iucn: string; iucn_label: string
  elev_range: number[]; habitats: string[]; active: string[]; endemic: boolean; is_noise: boolean
}
export interface Brief {
  plausibility_score: number | null
  verdict: string
  conflict_resolution: { type: string; explanation: string } | null
  brief: string
  recommended_actions: string[]
  source: string
  error?: string | null
  latency_ms?: number
  request?: Record<string, unknown>
}
export interface VideoInfo { url: string; duration: number | null; frames: { url: string; t: number | null; sharpness: number; quality: number; key: boolean }[]; key_frame_index: number; has_audio: boolean; frames_sampled: number }

export interface EvidenceRecord {
  title: string | null; date: string | null; place: string | null; url: string
  photo?: { url: string; attribution: string } | null; recordist?: string; quality?: string
}
export interface EvidenceSource {
  status: 'ok' | 'no_match' | 'unavailable' | 'needs_key' | 'skipped'
  note?: string; url?: string; scientific_name?: string; common_name?: string | null; rank?: string
  broad?: boolean; exact?: boolean; nearby_count?: number | null; recordings_total?: number
  photo?: { url: string; attribution: string } | null; records?: EvidenceRecord[]
}
export interface ExternalLookup {
  status: 'ok' | 'no_evidence' | 'no_candidate'
  trigger: 'bucket' | 'low_certainty' | 'requested'
  checked_at: string
  query: { label: string; scientific_name: string; probability: number | null } | null
  coordinates: { lat: number; lon: number; radius_km: number } | null
  sources: Partial<Record<'gbif' | 'inaturalist' | 'xeno_canto', EvidenceSource>>
}

export type ModalityStatus = 'audio_only' | 'image_only' | 'multimodal_agree' | 'multimodal_conflict'
export interface Triage {
  bucket: string; key: Bucket; decided_by: 'automatic' | 'reviewer'; summary: string; reasons: string[]; cautions: string[]
  evidence: { check: string; value: string; reading: string; ok: boolean | null }[]
}
export interface ConflictResolution {
  method: string; explanation: string; received: string[]; used: string | null; leading: string | null; relationship: string | null
  ecological_weighting_applied: boolean
  candidates: { modality: 'image' | 'audio'; label: string | null; name: string | null; confidence: number; signal_quality: number; is_animal: boolean; ecological_weight: number | null; weight: number }[]
}
export interface SslScores {
  status?: 'ok' | 'not_trained' | 'no_match'; ssl_consistency_score?: number | null; refined_novelty?: number | null
  modalities?: Partial<Record<'image' | 'audio', { ssl_consistency_score: number; original_consistency: number; refined_novelty: number | null; original_novelty: number | null; references: number; prototypes?: number; prototype_agreement?: number | null; nearest_prototype?: string | null; used_for_clusters: boolean }>>
}
export interface TtaRow {
  label: string; raw_confidence: number; tta_confidence: number; tta_calibrated_confidence: number; tta_label: string; same_label: boolean
  views: number; view_agreement: number; temperature: number; fitted: boolean; prototype_agreement: number | null; prototype_weight: number
}
export interface Tta { ok: boolean; error?: string; status?: string; modalities?: Partial<Record<'image' | 'audio', TtaRow>>; raw_confidence?: number | null; tta_calibrated_confidence?: number | null }
type Calibration = { mean_confidence: number; ece: number; brier: number }
export interface TtaStatus {
  enabled: boolean; audio_views: number; image_views: number; changes_bucket: boolean
  calibration: { audio?: { files: number; source: string; measured_at: string; accuracy_raw: number; accuracy_tta: number; tta_fixed: number; tta_broke: number; temperature: number; held_out: Record<'raw' | 'raw_temperature' | 'tta' | 'tta_temperature' | 'tta_calibrated', Calibration> } }
}
export interface SslSpace {
  train_share?: number; prototypes?: number
  real_available: number; real_used: number; real_held_out: number; real_views: number; synthetic_used: number; synthetic_views: number
  loss_first: number; loss_last: number; check_on: string; enough_real_data: boolean; active: boolean
  check: Record<'original' | 'adapted', { view_match: number; view_similarity: number }>
}
export interface SslStatus {
  trained: boolean; training: boolean; file: string; trained_at?: string | null; seconds?: number | null; error?: string | null; message?: string
  spaces: Partial<Record<'image' | 'audio', SslSpace>>
}
export type AcousticSurface = { ok: boolean; error?: string; amp: number[][]; freqs: number[]; duration_s: number; range_db: number; silent: boolean; classified_s?: number }
/** Made from a photo, not from sound, so it has no seconds, hertz or decibels. */
export interface ImageProxy { kind: 'image_proxy'; is_recorded_sound: false; badge: string; generated_from: string; brightness: number[][] }
export type RecordedProfile = AcousticSurface & { kind: 'recorded'; is_recorded_sound: true; generated_from: string; file_duration_s?: number }
export interface SpectrogramEntry {
  id: string; created_at: string; archived_at: string; origin: 'identify' | 'import'
  kind: 'recorded' | 'image_proxy' | 'unavailable'; is_recorded_sound: boolean; badge: string | null; note: string | null
  modality: 'image' | 'audio' | 'both'; name: string; scientific: string | null; bucket: Bucket; certainty: number
  site: string | null; region: string | null; habitat: string | null; image: string | null; duration_s: number | null
}
export interface SpectrogramArchive { total: number; unreadable: number; entries: SpectrogramEntry[] }

export interface Observation {
  id: string
  created_at: string
  source: string
  modality: 'image' | 'audio' | 'both'
  media: { image: string | null; audio: string | null; heatmap: string | null }
  video?: VideoInfo
  region?: RegionMatch | null
  taxonomy?: Taxonomy | null
  metadata: { lat?: number | null; lon?: number | null; elevation?: number | null; habitat?: string | null; time_of_day?: string | null; site?: string | null; notes?: string | null; sensor?: string | null; weather?: string | null }
  signal: { audio?: AudioSignal; image?: ImageSignal }
  predictions: { audio?: ModalityPrediction; image?: ModalityPrediction }
  fusion: { label: string; prob: number; conflict: boolean; primary: string; quality: number; note?: string; relationship?: string | null }
  conflict: boolean
  bucket: Bucket
  label: string | null
  label_display?: string
  species: SpeciesInfo | null
  reasons: string[]
  scores: { classifier: number; prototype_similarity: number; nearest_similarity: number; signal_quality: number; certainty: number; novelty: number; ncm_agree: boolean }
  nearest_prototypes: { label: string; similarity: number; custom: boolean; display: string }[]
  plausibility: { score: number | null; flags: string[]; checks: { check: string; ok: boolean; detail: string }[] }
  cluster_id: string | null
  cluster?: { id: string; name: string; tag: string | null; verified: boolean; size?: number }
  review: { status: string; by: string | null; note: string | null }
  priority: { score: number; novelty: number; risk: number; anomaly: number }
  brief: Brief
  external_lookup?: ExternalLookup
  triage?: Triage
  modality_status?: ModalityStatus
  conflict_resolution?: ConflictResolution
  ssl?: SslScores
  ssl_consistency_score?: number | null
  raw_confidence?: number | null
  tta_calibrated_confidence?: number | null
  tta?: Tta
  spectrogram_archive?: { ok: boolean; error?: string }
  neighbours?: { id: string; similarity: number; bucket: Bucket; label: string | null; cluster_id: string | null }[]
}
export interface Summary {
  id: string; created_at: string; modality: string; bucket: Bucket; label: string | null; label_name: string | null
  iucn: string | null; priority: number; novelty: number; risk: number; anomaly: number; certainty: number
  conflict: boolean; cluster_id: string | null; cluster_name: string | null; site: string | null; habitat: string | null
  elevation: number | null; lat: number | null; lon: number | null; time_of_day: string | null
  review_status: string; verdict: string | null; flags: string[]; source?: string
  region?: string | null; family?: string | null; atlas_key?: string | null
}
export interface ReferencePhoto { url: string; bundled: boolean; credit?: string | null; page?: string | null; source: string }
export interface CardPicture {
  upload: { kind: 'upload' | 'video' | 'sample'; url: string; observation_id: string } | null
  reference: ReferencePhoto | null
  pending: boolean
}
export interface AtlasCard {
  key: string; label: string | null; name: string; scientific: string | null; listed: boolean; group: string; class: string | null
  is_noise: boolean; count: number; buckets: Partial<Record<Bucket, number>>; first_seen: string; last_seen: string
  observation_ids: string[]; sites: number; elevations: number[]; picture: CardPicture
}
export interface Atlas { total: number; cards: AtlasCard[] }
export interface ForestRegion {
  name: string; kind: string; state: string; lat: number; lon: number; r_km: number
  forest_type: string; zone: string; significance: string
}
export interface RegionMatch extends ForestRegion { distance_km: number; inside: boolean; match: 'inside' | 'near' | 'nearest' }
export interface Lineage {
  kingdom: string; phylum: string; class: string | null; order: string | null; family: string | null
  genus: string | null; species: string | null; scientific: string | null; common: string | null
}
export interface FamilyInfo { common: string; class: string; order: string; diet: string | null; traits: string | null; reference?: boolean }
export interface FamilyPrediction { family: string; common: string; order: string; class: string; confidence: number; basis: string; alternatives: { family: string; share: number }[] }
export interface Taxonomy { status: 'known' | 'ambiguous' | 'novel'; lineage: Lineage | null; family_info: FamilyInfo | null; predicted?: FamilyPrediction | null }
export interface TaxSpecies {
  id: string; key: string; common: string; scientific: string | null; class: string | null; order: string | null; family: string | null; genus: string | null
  iucn: string | null; iucn_label: string | null; endemic: boolean; detections: number; ambiguous: number; novel: number
  unconfirmed: boolean; estimated: boolean; observation_ids: string[]; picture: CardPicture | null
  elev_range: number[]; habitats: string[]; active: string[]
}
export interface TaxFamily extends FamilyInfo {
  id: string; family: string; determined: boolean; class_common: string; species: string[]
  detections: number; ambiguous_detections: number; novel_detections: number; novel_ids: string[]
  elev_range: number[] | null; habitats: string[]; active: string[]
}
export interface TaxonomyTree { species: TaxSpecies[]; families: TaxFamily[]; placed: number; noise: number; unplaced_unknowns: number }
export interface SampleCase {
  id: string; title: string; subtitle: string; image: string | null; audio: string | null
  metadata: Observation['metadata']
}
export interface Mel {
  db: number[][]; mask: number[][]; mel_freqs: number[]; hop_s: number; duration_s: number
  db_min: number; db_max: number; waveform: number[]; bands: { id: string; label: string; lo: number; hi: number }[]
  analysis?: AudioSignal
}
export interface Point { id: string; x: number; y: number; bucket: Bucket; label: string | null; cluster_id: string | null; cluster_name: string | null; name?: string; confidence?: number | null; certainty?: number | null; priority: number; modality: string; source?: string }
export interface Cluster {
  id: string; name: string; tag: string | null; verified: boolean; size: number; mean_novelty: number
  habitats: string[]; sites: string[]; elevation_range: number[] | null; dominant_hz: number; members: string[]
}
export interface Discovery { method: string; points: Point[]; clusters: Cluster[]; unclustered_unknowns: number; buckets?: Partial<Record<Bucket, number>>; hdbscan?: { min_cluster_size: number; candidates: number; note: string | null }; known_groups: { label: string; name: string; size: number }[] }
export interface UnknownGroup {
  id: string; name: string; modality: 'image' | 'audio'; size: number; method: string; cohesion: number; approximate: boolean; embedding?: 'original' | 'original + ssl'
  buckets: Partial<Record<Bucket, number>>; closest_guess: { label: string; share: number }
  habitats: string[]; times: string[]; elevation_range: number[] | null; dominant_hz: number | null
  first_seen: string; last_seen: string
  members: { id: string; bucket: Bucket; similarity: number; created_at: string; image: string | null; site: string | null; habitat: string | null; tag: string | null }[]
}
export interface UnknownGroups { clusters: UnknownGroup[]; observations: number; ungrouped: number; skipped_non_animal: number; pending: number; error: string | null }
export interface Settings { known_threshold: number; novelty_threshold: number; min_signal_quality: number; min_snr_db: number }
export interface SystemStatus {
  chroma: { path: string; observation_vectors: number; prototype_vectors: number; embedding_dim: number; custom_prototypes: number; log_records: number }
  edge_impulse: { use_live_models: boolean; models: Record<string, { backend: string; connected: boolean; detail: string; info?: Record<string, unknown> }> }
  ssl_adapter?: SslStatus
  tta?: TtaStatus
  reasoner: { mode: string; inputs: string }
  settings: Settings
  defaults: Settings
  clusters: number
}
export type BucketCounts = Record<Bucket, number>
export interface Audit {
  total: number
  buckets: BucketCounts
  by_modality: Record<string, BucketCounts>
  noise_filter_rate: number
  noise_types: Record<string, number>
  cross_modal: { paired: number; agree: number; conflict: number; agreement_rate: number; resolutions: Record<string, number> }
  plausibility_alerts: { id: string; species: string; score: number; flags: string[]; site: string | null; elevation: number | null }[]
  habitats: ({ habitat: string } & BucketCounts)[]
  timeline: ({ date: string } & BucketCounts)[]
  iucn: Record<string, number>
  ambiguity_reasons: Record<string, number>
  certainty_hist: { edges: number[]; all: number[]; known: number[]; unknown: number[]; noise: number[]; ambiguous: number[] }
  review: Record<string, number>
  auto_resolved_rate: number
}
export interface Evaluation {
  n_scored: number; n_total: number
  confusion: Record<Bucket, Record<Bucket, number>>
  open_set_accuracy: number
  known: { n: number; accuracy: number; precision: number; per_species: { id: string; name: string; correct: number; n: number; recall: number }[] }
  unknown: { n: number; recall: number; precision: number; forced_classification_rate: number }
  noise: { n: number; recall: number; bio_lost_as_noise: number }
  uncertainty: { n: number; flagged_rate: number; silent_errors: number }
  clustering: { purity: number; coverage: number; recurring_groups: number; groups_found: number; clusters: number }
  calibration: { bin: string; n: number; accuracy: number; mean_certainty: number }[]
}
export interface IngestRow {
  row: number; file: string | null; image_file: string | null; audio_file: string | null; timestamp: string | null
  site: string | null; lat: number | null; lon: number | null; elevation: number | null; habitat: string | null
  time_of_day: string | null; annotation: string | null; annotation_raw: string | null; recorder: string | null; notes: string | null
}
export interface IngestProfile {
  rows_in: number; rows_out: number; columns: string[]; column_map: Record<string, string>; unmapped_columns: string[]
  duplicates: { rows: number; media: number }
  missing_before: Record<string, number>; missing_after: Record<string, number>
  completeness_before: number; completeness_after: number
  fixes: Record<string, number>; label_matching: Record<string, number>; class_balance: Record<string, number>
  issues: { row: number; type: string; detail: string }[]; issue_count: number
  rows: IngestRow[]
}
export interface SpeciesList { species: (SpeciesInfo & { audio_band: number[] })[]; habitats: string[]; iucn: Record<string, string> }

const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') ?? ''
export const mediaUrl = (u: string | null | undefined) => (u ? (u.startsWith('http') ? u : `${BASE}${u}`) : '')

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try { const j = await res.json(); msg = j.detail ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)) : msg } catch { /* not json */ }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}
const json = (method: string, body: unknown): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const api = {
  system: () => req<SystemStatus>('/api/system'),
  species: () => req<SpeciesList>('/api/species'),
  samples: () => req<{ cases: SampleCase[] }>('/api/samples'),
  analyzeSample: (id: string) => req<Observation>(`/api/samples/${id}/analyze`, { method: 'POST' }),
  simulateSample: (id: string) => req<Observation>(`/api/samples/${id}/analyze?persist=false`, { method: 'POST' }),
  analyze: (form: FormData) => req<Observation>('/api/analyze', { method: 'POST', body: form }),
  observations: (params: Record<string, string> = {}) => req<{ total: number; items: Summary[] }>(`/api/observations?${new URLSearchParams(params)}`),
  observation: (id: string) => req<Observation>(`/api/observations/${id}`),
  spectrogram: (id: string) => req<Mel>(`/api/observations/${id}/spectrogram`),
  surface: (id: string) => req<AcousticSurface>(`/api/observations/${id}/surface`),
  spectrogramArchive: () => req<SpectrogramArchive>('/api/spectrogram-archive'),
  spectrogramEntry: (id: string) => req<SpectrogramEntry & { profile: RecordedProfile | ImageProxy | null }>(`/api/spectrogram-archive/${id}`),
  evidence: async (id: string, format: 'md' | 'json') => {
    const res = await fetch(`${BASE}/api/observations/${id}/evidence?format=${format}`)
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
    return res.blob()
  },
  trainSsl: () => req<SslStatus>('/api/ssl/train', { method: 'POST' }),
  review: (id: string, body: { action: string; label?: string; name?: string; note?: string }) => req<Observation>(`/api/observations/${id}/review`, json('POST', body)),
  lookup: (id: string) => req<Observation>(`/api/observations/${id}/lookup`, { method: 'POST' }),
  unknownGroups: () => req<UnknownGroups>('/api/clusters'),
  discovery: () => req<Discovery>('/api/discovery'),
  forests: () => req<{ regions: ForestRegion[] }>('/api/forests'),
  taxonomy: () => req<TaxonomyTree>('/api/taxonomy'),
  atlas: () => req<Atlas>('/api/atlas'),
  recluster: () => req<{ clusters: number; noise_points: number }>('/api/clusters/recluster', { method: 'POST' }),
  tagCluster: (id: string, name: string, note?: string) => req<{ updated: number }>(`/api/clusters/${id}/tag`, json('POST', { name, note })),
  audit: () => req<Audit>('/api/audit'),
  updateSettings: (s: Partial<Settings> & { reroute?: boolean }) => req<{ settings: Settings; rerouted: number }>('/api/settings', json('PUT', s)),
  evaluation: () => req<Evaluation>('/api/evaluation'),
  ingestProfile: (file: File) => { const f = new FormData(); f.append('file', file); return req<IngestProfile>('/api/ingest/profile', { method: 'POST', body: f }) },
  ingestSampleUrl: () => `${BASE}/api/ingest/sample.csv`,
  reset: () => req<{ ok: boolean; observations: number }>('/api/reset?confirm=true', { method: 'POST' }),
  exportUrl: (format: 'csv' | 'json', bucket?: string) => `${BASE}/api/export?format=${format}${bucket ? `&bucket=${bucket}` : ''}`,
}
