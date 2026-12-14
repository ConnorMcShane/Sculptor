/** Shape grid resolution. 1536 and 2048 are experimental. */
export type ShapeResolution = 512 | 1024 | 1536 | 2048

export type SetupStatus = {
  ready: boolean
  system: {
    platform: string
    architecture: string
    macos: string | null
    apple_silicon: boolean
    memory_total_bytes: number
    memory_available_bytes: number
  }
  runtime: {
    python: string
    python_available: boolean
    engine_path: string
    engine_available: boolean
    mlx_available: boolean
    mlx_device: string | null
  }
  models: {
    pixal3d_available: boolean
    pixal3d_missing: string[]
    pixal3d_directory: string
    dinov3_available: boolean
    dinov3_directory: string
    naf_available: boolean
    naf_path: string
  moge_available: boolean
  moge_directory: string
    sparse_decoder_available: boolean
    texture_decoder_available: boolean
  }
  hugging_face: {
    cli_available: boolean
    authenticated: boolean
    dinov3_access_url: string
  }
  storage: {
    free_bytes: number
    download_required_bytes: number
  }
}

export type GenerationSettings = {
  resolution: ShapeResolution
  texture_size: 1024 | 2048 | 4096
  target_faces: number
  quantize: 0 | 4 | 8
  seed: number
  remove_background: boolean
  estimate_camera: boolean
  keep_largest: boolean
  save_checkpoints: boolean
  smoothing_passes: number
  solid_grid: -1 | 0 | 512 | 768 | 1024
  shape_steps: number
  shape_guidance: number
  texture_steps: number
  texture_guidance: number
}

export type JobKind = 'shape' | 'image' | 'edit'

/** Settings of an image job, as the backend stores them in `job.settings`. */
export type ImageSettings = {
  prompt: string
  count: number
  size: 512 | 768 | 1024
  aspect: '1:1' | '3:4' | '2:3'
  width: number
  height: number
  steps: number
  refs: number
  seed: number
}

/** The form for making images. Refs are at most three images. */
export type ImageRequest = {
  prompt: string
  count: number
  size: 512 | 768 | 1024
  aspect: '1:1' | '3:4' | '2:3'
  /** Null asks the backend to pick and record a seed. */
  seed: number | null
  refs: File[]
  /** Refine the face in a second pass against a crop of the first reference. Needs refs. */
  keepFace?: boolean
}

export const IMAGE_REFERENCE_LIMIT = 3
export const IMAGE_PROMPT_LIMIT = 2000

/** The multipart form POST /api/images expects. */
export function buildImageForm(input: ImageRequest): FormData {
  const form = new FormData()
  form.append('prompt', input.prompt.trim())
  form.append('count', String(input.count))
  form.append('size', String(input.size))
  form.append('aspect', input.aspect)
  if (input.seed !== null) form.append('seed', String(input.seed))
  if (input.keepFace) form.append('keep_face', 'true')
  for (const ref of input.refs) form.append('refs', ref, ref.name)
  return form
}

/** Image settings of an image job. The backend stores them in the shared `settings` field. */
export function imageSettingsOf(job: GenerationJob): ImageSettings | null {
  return job.kind === 'image' ? (job.settings as unknown as ImageSettings) : null
}

export type GenerationJob = {
  id: string
  /** Missing on jobs saved before kinds existed; treat as 'shape'. */
  kind?: JobKind
  /** Image jobs: the candidate numbers (1-based) that exist on disk. */
  candidates?: number[] | null
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  stage: string
  created_at: string
  duration_seconds: number | null
  original_name: string
  image: { width: number; height: number; size_bytes: number; format: string }
  settings: GenerationSettings
  error: string | null
  /** A note about how the job ran, such as a fallback to the first pass. */
  note?: string | null
  logs: string[]
  memory_bytes: number | null
  has_model: boolean
  can_resume: boolean
  /** Changes whenever model.glb is rewritten; use it to bust the viewer's cache. */
  model_version: number | null
  has_previous_model: boolean
  detail: { box: [number, number, number, number]; resolution: 512 | 1024 } | null
  /** 1-based place in the queue while queued, otherwise null. */
  queue_position: number | null
}

export type SetupProgress = {
  status: 'idle' | 'running' | 'complete' | 'failed'
  kind?: 'runtime' | 'download' | null
  message?: string | null
  logs: string[]
}

export type MeshDiagnostics = {
  watertight: boolean
  non_manifold_edges: number
  components: number
  bounds_dimensions: number[]
  triangles: number
  printable: false
  warning: string
}

/** A point on the model in normalised bounding-box coordinates (0 to 1 on each axis). */
export type EditPick = { centre: [number, number, number]; radius: number }

export type EditToolCall = {
  name?: string
  arguments?: Record<string, unknown>
  ok?: boolean
  summary?: string | null
  error?: string | null
}

export type EditVersion = {
  number: number
  instruction: string
  pick: EditPick | null
  status: 'ready' | 'no_change' | 'failed'
  note: string
  tool_calls: EditToolCall[]
  texture: 'kept' | 'patched' | 'baked' | 'none'
  untextured_area_pct: number
  self_check: { round: number; verdict: 'YES' | 'NO'; reason: string }[]
  located: unknown[]
  size_mm_before: { x: number; y: number; z: number } | null
  size_mm_after: { x: number; y: number; z: number } | null
  stop_reason?: string | null
  created_at: string
  error?: string
}

export type EditPending = {
  id: string
  status: 'queued' | 'running'
  stage: string | null
  version: number
  instruction: string
}

export type EditList = {
  versions: EditVersion[]
  pending: EditPending[]
  accepted: number | null
}

export type EditRequest = { instruction: string; pick?: EditPick; vision?: boolean }

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init)
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: unknown } | null
    const detail = body?.detail
    const message = typeof detail === 'string'
      ? detail
      : detail && typeof detail === 'object' && 'message' in detail
        ? String(detail.message)
        : response.statusText
    throw new Error(message || `Request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}

export const api = {
  status: () => request<SetupStatus>('/status'),
  jobs: () => request<GenerationJob[]>('/jobs'),
  job: (id: string) => request<GenerationJob>(`/jobs/${id}`),
  setupProgress: () => request<SetupProgress>('/setup/progress'),
  installRuntime: () => request<SetupProgress>('/setup/runtime', { method: 'POST' }),
  downloadModels: () => request<SetupProgress>('/setup/download', { method: 'POST' }),
  validateImage: (file: File) => {
    const form = new FormData()
    form.append('image', file)
    return request<{ filename: string; width: number; height: number; format: string; size_bytes: number }>(
      '/validate-image', { method: 'POST', body: form },
    )
  },
  generate: (file: File, settings: GenerationSettings) => {
    const form = new FormData()
    form.append('image', file)
    form.append('settings', JSON.stringify(settings))
    return request<GenerationJob>('/jobs', { method: 'POST', body: form })
  },
  listEdits: (id: string) => request<EditList>(`/jobs/${id}/edits`),
  createEdit: (id: string, body: EditRequest) =>
    request<GenerationJob>(`/jobs/${id}/edits`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ vision: true, ...body }),
    }),
  acceptEdit: (id: string, number: number) =>
    request<GenerationJob>(`/jobs/${id}/edits/${number}/accept`, { method: 'POST' }),
  discardEdit: (id: string, number: number) =>
    request<{ deleted: number }>(`/jobs/${id}/edits/${number}`, { method: 'DELETE' }),
  editModelUrl: (id: string, number: number) => `/api/jobs/${id}/edits/${number}/model`,
  editViewUrl: (id: string, number: number, name: string) =>
    `/api/jobs/${id}/edits/${number}/views/${name}`,
  makeImages: (input: ImageRequest) =>
    request<GenerationJob>('/images', { method: 'POST', body: buildImageForm(input) }),
  candidateUrl: (jobId: string, index: number) => `/api/jobs/${jobId}/candidates/${index}`,
  useCandidate: (jobId: string, index: number) =>
    request<GenerationJob>(`/jobs/${jobId}/candidates/${index}/use`, { method: 'POST' }),
  cancel: (id: string) => request<GenerationJob>(`/jobs/${id}/cancel`, { method: 'POST' }),
  resume: (id: string) => request<GenerationJob>(`/jobs/${id}/resume`, { method: 'POST' }),
  refineRegion: (id: string, box: [number, number, number, number], resolution: 512 | 1024 = 512) =>
    request<GenerationJob>(`/jobs/${id}/detail`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ box, resolution }),
    }),
  saveModel: (id: string, glb: ArrayBuffer) =>
    request<GenerationJob>(`/jobs/${id}/model`, {
      method: 'POST',
      headers: { 'Content-Type': 'model/gltf-binary' },
      body: glb,
    }),
  /** Set the queue order; returns the queued jobs in their new order. */
  reorderQueue: (order: string[]) =>
    request<GenerationJob[]>('/queue', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ order }),
    }),
  remove: (id: string) => request<{ deleted: boolean }>(`/jobs/${id}`, { method: 'DELETE' }),
  convertStl: (id: string) => request<{ download_url: string; diagnostics: MeshDiagnostics }>(
    `/jobs/${id}/stl`, { method: 'POST' },
  ),
}