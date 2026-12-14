import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { buildImageForm, IMAGE_REFERENCE_LIMIT } from './api'
import type { GenerationJob, ImageRequest, SetupStatus } from './api'
import { addReferences, canSubmitImage, CANDIDATE_MIME, MakeImagePanel, REFERENCE_LIMIT_MESSAGE } from './components/MakeImagePanel'
import { JobQueue } from './components/JobQueue'
import { editPreviewLabel } from './components/EditPanel'
import { ImageCandidates } from './components/ImageCandidates'

vi.mock('./ModelViewer', () => ({ ModelViewer: () => <div data-testid="viewer" /> }))

const file = (name: string) => new File(['png'], name, { type: 'image/png' })

const readySetup: SetupStatus = {
  ready: true,
  system: { platform: 'macOS-14.2', architecture: 'arm64', macos: '14.2', apple_silicon: true,
    memory_total_bytes: 16_000_000_000, memory_available_bytes: 8_000_000_000 },
  runtime: { python: '/p', python_available: true, engine_path: '/e', engine_available: true,
    mlx_available: true, mlx_device: 'gpu' },
  models: { pixal3d_available: true, pixal3d_missing: [], pixal3d_directory: '/c', dinov3_available: true,
    dinov3_directory: '/d', naf_available: true, naf_path: '/n', moge_available: true, moge_directory: '/m',
    sparse_decoder_available: true, texture_decoder_available: true },
  hugging_face: { cli_available: true, authenticated: true, dinov3_access_url: 'https://example.test' },
  storage: { free_bytes: 100_000_000_000, download_required_bytes: 27_000_000_000 },
} as unknown as SetupStatus

function imageJob(overrides: Partial<GenerationJob> = {}): GenerationJob {
  return {
    id: 'img1', kind: 'image', status: 'completed', stage: 'Complete',
    created_at: '2026-01-01T00:00:00Z', duration_seconds: 60, original_name: 'a garden gnome',
    image: null as unknown as GenerationJob['image'],
    settings: { prompt: 'a garden gnome', count: 2, size: 1024, aspect: '3:4', width: 768, height: 1024,
      steps: 4, refs: 0, seed: 40 } as unknown as GenerationJob['settings'],
    error: null, logs: [], memory_bytes: null, has_model: false, can_resume: false,
    model_version: null, has_previous_model: false, detail: null, queue_position: null,
    candidates: [1, 2], ...overrides,
  }
}

// A shape job made from a candidate: the backend always gives it its image size.
const candidateJob = (id: string): GenerationJob => ({
  ...imageJob({ id, kind: 'shape', original_name: 'candidate-1.png', status: 'queued', queue_position: 1,
    stage: 'Queued', candidates: null }),
  settings: {} as GenerationJob['settings'],
  image: { width: 768, height: 1024, size_bytes: 1000, format: 'PNG' },
})

beforeEach(() => {
  const values = new Map<string, string>()
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value),
    removeItem: (key: string) => values.delete(key),
  })
  vi.stubGlobal('URL', Object.assign(URL, {
    createObjectURL: vi.fn(() => 'blob:preview'),
    revokeObjectURL: vi.fn(),
  }))
})
afterEach(() => vi.unstubAllGlobals())

describe('image job helpers', () => {
  it('builds the multipart form the backend expects', async () => {
    const refs = [file('a.png'), file('b.png')]
    const form = buildImageForm({ prompt: '  a gnome  ', count: 3, size: 768, aspect: '2:3', seed: 9, refs })
    expect(form.get('prompt')).toBe('a gnome')
    expect(form.get('count')).toBe('3')
    expect(form.get('size')).toBe('768')
    expect(form.get('aspect')).toBe('2:3')
    expect(form.get('seed')).toBe('9')
    expect(form.getAll('refs')).toHaveLength(2)
  })

  it('sends keep_face only when the face is to be kept', () => {
    const on = buildImageForm({ prompt: 'x', count: 1, size: 1024, aspect: '3:4', seed: null, refs: [file('a.png')], keepFace: true })
    expect(on.get('keep_face')).toBe('true')
    const off = buildImageForm({ prompt: 'x', count: 1, size: 1024, aspect: '3:4', seed: null, refs: [file('a.png')] })
    expect(off.has('keep_face')).toBe(false)
  })

  it('leaves the seed out when none is chosen', () => {
    const form = buildImageForm({ prompt: 'x', count: 1, size: 1024, aspect: '1:1', seed: null, refs: [] })
    expect(form.has('seed')).toBe(false)
    expect(form.has('refs')).toBe(false)
  })

  it('refuses a fourth reference', () => {
    const current = [file('1.png'), file('2.png')]
    const result = addReferences(current, [file('3.png'), file('4.png')])
    expect(IMAGE_REFERENCE_LIMIT).toBe(3)
    expect(result.refs).toHaveLength(3)
    expect(result.refused).toBe(true)
  })

  it('needs a prompt of 1 to 2000 characters', () => {
    expect(canSubmitImage('   ')).toBe(false)
    expect(canSubmitImage('gnome')).toBe(true)
    expect(canSubmitImage('x'.repeat(2001))).toBe(false)
  })
})

describe('MakeImagePanel', () => {
  it('shows the limit message when a fourth reference is chosen', async () => {
    render(<MakeImagePanel busy={false} onSubmit={vi.fn(async () => undefined)} />)
    const input = document.querySelector('.ref-add input') as HTMLInputElement
    fireEvent.change(input, { target: { files: [file('1.png'), file('2.png'), file('3.png'), file('4.png')] } })
    expect(await screen.findByText(REFERENCE_LIMIT_MESSAGE)).toBeInTheDocument()
    expect(screen.getAllByRole('img').filter((img) => img.getAttribute('alt')?.startsWith('Reference'))).toHaveLength(3)
  })

  it('keeps the face checkbox off until a reference is added, then sends keepFace', async () => {
    const onSubmit = vi.fn(async (_input: ImageRequest) => undefined)
    render(<MakeImagePanel busy={false} onSubmit={onSubmit} />)
    const keep = screen.getByRole('checkbox', { name: /keep facial features/i }) as HTMLInputElement
    expect(keep).toBeDisabled()
    const input = document.querySelector('.ref-add input') as HTMLInputElement
    fireEvent.change(input, { target: { files: [file('me.png')] } })
    expect(keep).toBeEnabled()
    fireEvent.click(keep)
    expect(keep.checked).toBe(true)
    fireEvent.change(document.querySelector('textarea') as HTMLTextAreaElement, { target: { value: 'a portrait' } })
    fireEvent.click(screen.getByRole('button', { name: /make image/i }))
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(onSubmit.mock.calls[0][0]).toMatchObject({ keepFace: true })
  })

  it('makes one image at a time (no count option) and says "Add to queue" while busy', async () => {
    const onSubmit = vi.fn(async (_input: ImageRequest) => undefined)
    const { rerender } = render(<MakeImagePanel busy={false} onSubmit={onSubmit} />)
    fireEvent.change(document.querySelector('textarea') as HTMLTextAreaElement, { target: { value: 'a gnome' } })
    expect(screen.queryByLabelText(/COUNT/i)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /make image/i }))
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(onSubmit.mock.calls[0][0]).toMatchObject({ prompt: 'a gnome', count: 1, size: 1024, aspect: '3:4', seed: null })
    rerender(<MakeImagePanel busy onSubmit={onSubmit} />)
    expect(screen.getByRole('button', { name: /add to queue/i })).toBeDisabled()
  })
})

describe('opening a completed edit', () => {
  it('opens its parent model at that version instead of a model of its own', async () => {
    const parent = imageJob({ id: 'p1', kind: 'shape', original_name: 'gnome.png', candidates: null, has_model: true,
      image: { width: 768, height: 1024, size_bytes: 1000, format: 'png' },
      settings: { resolution: 1024, seed: 5 } as unknown as GenerationJob['settings'] })
    const edit = imageJob({ id: 'e1', kind: 'edit', original_name: 'Edit: give it a round flat base', candidates: null,
      has_model: false, settings: { parent: 'p1', version: 1, instruction: 'give it a round flat base', pick: null } as unknown as GenerationJob['settings'] })
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      let body: unknown = { status: 'idle', logs: [] }
      if (url.endsWith('/api/status')) body = readySetup
      else if (url.endsWith('/api/jobs')) body = [edit, parent]
      else if (url.endsWith('/api/jobs/p1/edits')) body = { versions: [], pending: [], accepted: null }
      return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
    }))
    render(<App />)
    const row = await waitFor(() => {
      const item = Array.from(document.querySelectorAll<HTMLElement>('.queue-done'))
        .find((element) => element.textContent?.includes('round flat base'))
      expect(item).toBeTruthy()
      return item as HTMLElement
    })
    fireEvent.click(row)
    expect(await screen.findByText(editPreviewLabel(1))).toBeInTheDocument()
  })
})

describe('loading a job into the form', () => {
  it('fills the prompt, size, aspect and seed from the job it was made with', () => {
    const job = imageJob({ settings: { prompt: 'a lantern at dusk', count: 1, size: 768, aspect: '2:3', width: 512, height: 768,
      steps: 4, refs: 0, seed: 77, keep_face: false } as unknown as GenerationJob['settings'] })
    render(<MakeImagePanel busy={false} onSubmit={vi.fn(async () => undefined)} source={job} loadKey={1} />)
    expect((document.querySelector('textarea') as HTMLTextAreaElement).value).toBe('a lantern at dusk')
    expect((screen.getByLabelText(/SEED/i) as HTMLInputElement).value).toBe('77')
    expect((screen.getByLabelText(/SIZE/i) as HTMLSelectElement).value).toBe('768')
    expect((screen.getByLabelText(/ASPECT/i) as HTMLSelectElement).value).toBe('2:3')
  })
})

describe('ImageCandidates', () => {
  it('renders one tile per candidate and marks missing ones', () => {
    const threeWay = imageJob({ candidates: [1, 3] })
    threeWay.settings = { ...(threeWay.settings as unknown as Record<string, unknown>), count: 3 } as unknown as GenerationJob['settings']
    render(<ImageCandidates job={threeWay} onUse={vi.fn()} />)
    expect(screen.getAllByRole('img').filter((img) => img.getAttribute('alt')?.startsWith('Candidate'))).toHaveLength(2)
    expect(screen.getByText('Not made')).toBeInTheDocument()
  })

  it('"Use as input" calls onUse with that candidate', async () => {
    const onUse = vi.fn(async () => undefined)
    render(<ImageCandidates job={imageJob()} onUse={onUse} />)
    fireEvent.click(screen.getAllByRole('button', { name: /use as input/i })[1])
    await waitFor(() => expect(onUse).toHaveBeenCalledWith(2))
  })
})

describe('iterating on a generated image', () => {
  it('dropping a generated candidate onto the references adds it as a reference image', async () => {
    const fetched: string[] = []
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      fetched.push(String(input))
      return new Response(new Uint8Array([137, 80, 78, 71]), { status: 200, headers: { 'Content-Type': 'image/png' } })
    }))
    render(<MakeImagePanel busy={false} onSubmit={vi.fn(async () => undefined)} />)
    const references = screen.getByText(/drop a generated image here/).closest('.image-field') as HTMLElement
    fireEvent.drop(references, {
      dataTransfer: {
        types: [CANDIDATE_MIME],
        files: [],
        getData: (type: string) => (type === CANDIDATE_MIME ? JSON.stringify({ jobId: 'img1', index: 2 }) : ''),
      },
    })
    // The fetch and blob read are async; give the slow CI runner more than the default 1 s.
    expect(await screen.findByAltText('Reference 1: candidate-2.png', {}, { timeout: 5000 })).toBeInTheDocument()
    expect(fetched).toEqual(['/api/jobs/img1/candidates/2'])
  })

  it('the queue lists completed generations of both kinds and opens them', () => {
    const onOpen = vi.fn()
    const model = imageJob({ id: 'shape9', kind: 'shape', original_name: 'gnome.png', candidates: null, has_model: true })
    render(
      <JobQueue running={null} queued={[]} completed={[imageJob(), model]} selectedId={null}
        onOpen={onOpen} onCancelRunning={vi.fn()} onRemove={vi.fn()} onReorder={vi.fn()} />,
    )
    const completed = screen.getByText('Completed').parentElement as HTMLElement
    expect(within(completed).getAllByRole('button').map((node) => node.textContent)).toHaveLength(2)
    fireEvent.click(within(completed).getByText('gnome.png'))
    expect(onOpen).toHaveBeenCalledWith('shape9')
  })
})

describe('Image jobs in the studio', () => {
  it('opens a finished image job, uses candidate 1 and selects the new 3D job', async () => {
    const calls: string[] = []
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      calls.push(`${method} ${url}`)
      let body: unknown = { status: 'idle', logs: [] }
      if (url.endsWith('/api/status')) body = readySetup
      else if (url.endsWith('/api/jobs') && method === 'GET') body = [imageJob()]
      else if (url.endsWith('/api/jobs/img1/candidates/1/use')) body = candidateJob('shape1')
      return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
    }))
    render(<App />)

    // The name also appears under Completed in the queue, so open it from the sidebar's recent list.
    const recent = await waitFor(() => {
      const element = document.querySelector('.sidebar-history') as HTMLElement | null
      expect(element).not.toBeNull()
      return element as HTMLElement
    })
    fireEvent.click(await within(recent).findByRole('button', { name: /a garden gnome/ }))
    expect(await screen.findByRole('region', { name: /image candidates/i })).toBeInTheDocument()
    fireEvent.click(screen.getAllByRole('button', { name: /use as input/i })[0])

    // The candidate is fetched and loaded into the photo upload; no job is started for it.
    await waitFor(() => expect(calls).toContain('GET /api/jobs/img1/candidates/1'))
    // Only the upload's validation call is a POST; no generation job is created.
    expect(calls.filter((call) => call.startsWith('POST') && !call.includes('/api/validate-image'))).toEqual([])
    expect(await screen.findByAltText('Selected image for 3D generation')).toBeInTheDocument()
  })

  it('the Make image mode is one click away and hides the photo Generate button', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      const body = url.endsWith('/api/status') ? readySetup : url.endsWith('/api/jobs') ? [] : { status: 'idle', logs: [] }
      return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
    }))
    render(<App />)
    expect(await screen.findByRole('button', { name: /generate model/i })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Make image' }))
    expect(screen.getByRole('form', { name: /make image/i })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /generate model/i })).not.toBeInTheDocument()
  })
})
