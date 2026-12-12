import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import type { GenerationJob, SetupStatus } from './api'

vi.mock('./ModelViewer', () => ({
  ModelViewer: ({ url, showTexture, sculpt }: { url: string; showTexture?: boolean; sculpt?: { enabled: boolean } | null }) => (
    <div
      data-testid="viewer"
      data-url={url}
      data-texture={String(showTexture)}
      data-sculpt={String(Boolean(sculpt?.enabled))}
    />
  ),
}))

const incompleteSetup: SetupStatus = {
  ready: false,
  system: {
    platform: 'macOS-14.2', architecture: 'arm64', macos: '14.2', apple_silicon: true,
    memory_total_bytes: 16_000_000_000, memory_available_bytes: 8_000_000_000,
  },
  runtime: {
    python: '/local/.inference-venv/bin/python', python_available: true,
    engine_path: '/local/engine', engine_available: true, mlx_available: true, mlx_device: 'Device(gpu, 0)',
  },
  models: {
    pixal3d_available: false, pixal3d_missing: ['shape.safetensors'], pixal3d_directory: '/cache/pixal3d',
    dinov3_available: false, dinov3_directory: '/cache/dino', naf_available: false, naf_path: '/engine/naf.safetensors', moge_available: false, moge_directory: '/cache/moge',
    sparse_decoder_available: false, texture_decoder_available: false,
  },
  hugging_face: { cli_available: true, authenticated: true, dinov3_access_url: 'https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m' },
  storage: { free_bytes: 100_000_000_000, download_required_bytes: 27_000_000_000 },
}

const readySetup: SetupStatus = {
  ...incompleteSetup,
  ready: true,
  models: {
    ...incompleteSetup.models,
    pixal3d_available: true,
    pixal3d_missing: [],
    dinov3_available: true,
    naf_available: true,
    sparse_decoder_available: true,
    texture_decoder_available: true,
  },
}

function mockApi(setup: SetupStatus) {
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    const body = url.endsWith('/api/status') ? setup
      : url.endsWith('/api/jobs') ? []
        : url.endsWith('/edits') ? { versions: [], pending: [], accepted: null }
          : { status: 'idle', logs: [] }
    return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
  }))
}

describe('Sculptor', () => {
  beforeEach(() => {
    const values = new Map<string, string>()
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => values.set(key, value),
      removeItem: (key: string) => values.delete(key),
    })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('explains gated DINOv3 setup without requesting a token in the UI', async () => {
    mockApi(incompleteSetup)
    render(<App />)

    expect(await screen.findByText('DINOv3 requires approved access')).toBeInTheDocument()
    expect(screen.getByText(/you do not need to paste a token here/i)).toBeInTheDocument()
    expect(screen.getByText(/authentication alone does not grant gated access/i)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /open dinov3 model page/i })).toHaveAttribute('href', incompleteSetup.hugging_face.dinov3_access_url)
    expect(screen.getByRole('button', { name: /download model weights/i })).toBeEnabled()
  })

  it('opens the studio with generation disabled until an image is validated', async () => {
    mockApi(readySetup)
    render(<App />)

    expect(await screen.findByRole('button', { name: /Generate model/i })).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('button', { name: /generate model/i })).toBeDisabled())
    expect(screen.getByLabelText(/Shape resolution/)).toHaveValue('1024')
  })

  it('allows selecting 1024 on 16 GB hardware without blocking generation', async () => {
    mockApi(readySetup)
    render(<App />)

    const resolution = await screen.findByLabelText(/Shape resolution/)
    fireEvent.change(resolution, { target: { value: '1024' } })

    expect(resolution).toHaveValue('1024')
    expect(screen.getAllByText(/peaks around 13 to 17 GB/i).length).toBeGreaterThan(0)
    expect(screen.queryByText(/requires 64 GB/i)).not.toBeInTheDocument()

    fireEvent.change(resolution, { target: { value: '2048' } })
    expect(resolution).toHaveValue('2048')
    expect(screen.getByText(/trained up to 1024, so 2048/i)).toBeInTheDocument()
    expect(screen.getByText(/2048 PX EXPERIMENTAL/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /generate model/i })).toBeInTheDocument()
  })

  it('exposes watertight grid and smoothing pass controls under advanced options', async () => {
    mockApi(readySetup)
    render(<App />)

    await screen.findByLabelText(/Shape resolution/)
    const grid = screen.getByLabelText(/Watertight grid/)
    expect(grid).toHaveValue('768')
    fireEvent.change(grid, { target: { value: '-1' } })
    expect(grid).toHaveValue('-1')

    const passes = screen.getByLabelText(/Smoothing passes/)
    expect(passes).toHaveValue(6)
    fireEvent.change(passes, { target: { value: '45' } })
    fireEvent.blur(passes)
    expect(passes).toHaveValue(40)
  })

  describe('region refinement', () => {
    const job = {
      id: '11111111-1111-1111-1111-111111111111', status: 'completed', stage: 'Complete',
      created_at: '2026-12-01T00:00:00Z', duration_seconds: 900, original_name: 'angel.png',
      image: { width: 1000, height: 500, size_bytes: 1000, format: 'PNG' },
      settings: {}, error: null, logs: [], memory_bytes: null, has_model: true, can_resume: false,
      model_version: 111, has_previous_model: false, detail: null,
    } as unknown as GenerationJob

    function mockJobs(current: () => GenerationJob, posts: { url: string; body: unknown }[]) {
      vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input)
        if (init?.method === 'POST') {
          posts.push({ url, body: JSON.parse(String(init.body)) })
          return new Response(JSON.stringify({ ...current(), status: 'running', stage: 'Preparing region' }), { status: 200 })
        }
        const body = url.endsWith('/api/status') ? readySetup
          : url.endsWith('/api/jobs') ? [current()]
            : url.endsWith('/edits') ? { versions: [], pending: [], accepted: null }
              : { status: 'idle', logs: [] }
        return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
      }))
    }

    it('posts the selected box from the source card', async () => {
      const posts: { url: string; body: unknown }[] = []
      mockJobs(() => job, posts)
      render(<App />)

      fireEvent.click(await screen.findByRole('button', { name: /Refine a region/ }))
      const dialog = screen.getByRole('dialog', { name: 'Select a region' })
      const img = dialog.querySelector('img') as HTMLImageElement
      expect(img.getAttribute('src')).toBe(`/api/jobs/${job.id}/original`)
      Object.defineProperty(img, 'naturalWidth', { value: 1000 })
      Object.defineProperty(img, 'naturalHeight', { value: 500 })
      fireEvent.load(img)
      fireEvent.click(screen.getByRole('button', { name: 'Refine this region' }))

      await waitFor(() => expect(posts).toHaveLength(1))
      expect(posts[0]).toEqual({
        url: `/api/jobs/${job.id}/detail`,
        body: { box: [417, 167, 584, 334], resolution: 512 },
      })
      expect(await screen.findByText('Preparing region')).toBeInTheDocument()
    })

    it('reloads the viewer when the model version changes', async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true })
      let current = job
      mockJobs(() => current, [])
      render(<App />)

      const viewer = await screen.findByTestId('viewer')
      expect(viewer.dataset.url).toBe(`/api/jobs/${job.id}/download?v=111`)
      current = { ...job, model_version: 222 }
      await vi.advanceTimersByTimeAsync(5200)
      await waitFor(() =>
        expect(screen.getByTestId('viewer').dataset.url).toBe(`/api/jobs/${job.id}/download?v=222`))
      vi.useRealTimers()
    })
  })

  describe('generation queue', () => {
    const base = {
      created_at: '2026-12-01T00:00:00Z', duration_seconds: 30,
      image: { width: 1000, height: 500, size_bytes: 1000, format: 'PNG' },
      settings: { resolution: 1024, target_faces: 300000 }, error: null, logs: [], memory_bytes: null,
      has_model: false, can_resume: false, model_version: null, has_previous_model: false, detail: null,
    }
    const running = { ...base, id: 'run', status: 'running', stage: 'Generating shape', original_name: 'santa.png', queue_position: null }
    const first = { ...base, id: 'q1', status: 'queued', stage: 'Queued', original_name: 'angel.png', queue_position: 1 }
    const second = { ...base, id: 'q2', status: 'queued', stage: 'Queued', original_name: 'robot.png', queue_position: 2 }

    function mockQueue(calls: { method: string; url: string; body?: unknown }[]) {
      vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input)
        const method = init?.method ?? 'GET'
        if (method !== 'GET') {
          calls.push({ method, url, body: init?.body ? JSON.parse(String(init.body)) : undefined })
          const reply = method === 'PUT' ? [{ ...second, queue_position: 1 }, { ...first, queue_position: 2 }] : { deleted: true }
          return new Response(JSON.stringify(reply), { status: 200, headers: { 'Content-Type': 'application/json' } })
        }
        const body = url.endsWith('/api/status') ? readySetup
          : url.endsWith('/api/jobs') ? [second, running, first]
            : url.endsWith('/edits') ? { versions: [], pending: [], accepted: null }
              : { status: 'idle', logs: [] }
        return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
      }))
    }

    const names = () => Array.from(document.querySelectorAll('.queue-item .queue-copy b')).map((node) => node.textContent)

    it('lists the running job and the queue in order in the right-hand queue column', async () => {
      mockQueue([])
      render(<App />)

      const queue = await screen.findByRole('region', { name: 'Generation queue' })
      expect(queue).toHaveTextContent('santa.png')
      expect(queue).toHaveTextContent('2 waiting')
      await waitFor(() => expect(names()).toEqual(['angel.png', 'robot.png']))
      expect(screen.getByText(/Generation running · 2 queued/)).toBeInTheDocument()
      expect(screen.getByRole('button', { name: /Add to queue/ })).toBeInTheDocument()
    })

    it('reorders with the move buttons and by dragging', async () => {
      const calls: { method: string; url: string; body?: unknown }[] = []
      mockQueue(calls)
      render(<App />)

      fireEvent.click(await screen.findByRole('button', { name: 'Move robot.png up' }))
      await waitFor(() => expect(calls).toHaveLength(1))
      expect(calls[0]).toEqual({ method: 'PUT', url: '/api/queue', body: { order: ['q2', 'q1'] } })
      await waitFor(() => expect(names()).toEqual(['robot.png', 'angel.png']))

      // Drag robot (now first) below angel.
      const [top, bottom] = Array.from(document.querySelectorAll('.queue-item'))
      const dataTransfer = { setData: () => undefined, effectAllowed: '', dropEffect: '' }
      fireEvent.dragStart(top, { dataTransfer })
      fireEvent.dragOver(bottom, { dataTransfer, clientY: 10 })
      fireEvent.drop(bottom, { dataTransfer })
      await waitFor(() => expect(calls).toHaveLength(2))
      expect(calls[1].body).toEqual({ order: ['q1', 'q2'] })
    })

    it('removes a queued job', async () => {
      const calls: { method: string; url: string; body?: unknown }[] = []
      mockQueue(calls)
      render(<App />)

      fireEvent.click(await screen.findByRole('button', { name: 'Remove angel.png from the queue' }))
      await waitFor(() => expect(calls).toEqual([{ method: 'DELETE', url: '/api/jobs/q1', body: undefined }]))
      await waitFor(() => expect(names()).toEqual(['robot.png']))
    })
  })

  describe('viewer tools', () => {
    const job = {
      id: '22222222-2222-2222-2222-222222222222', status: 'completed', stage: 'Complete',
      created_at: '2026-12-01T00:00:00Z', duration_seconds: 900, original_name: 'angel.png',
      image: { width: 1000, height: 500, size_bytes: 1000, format: 'PNG' },
      settings: {}, error: null, logs: [], memory_bytes: null, has_model: true, can_resume: false,
      model_version: 1, has_previous_model: false, detail: null,
    }

    function mockOneJob() {
      vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input)
        const body = url.endsWith('/api/status') ? readySetup
          : url.endsWith('/api/jobs') ? [job]
            : url.endsWith('/edits') ? { versions: [], pending: [], accepted: null }
              : { status: 'idle', logs: [] }
        return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
      }))
    }

    it('toggles the texture off and on', async () => {
      mockOneJob()
      render(<App />)
      const viewer = await screen.findByTestId('viewer')
      expect(viewer.dataset.texture).toBe('true')
      fireEvent.click(screen.getByRole('button', { name: 'Hide texture' }))
      expect(screen.getByTestId('viewer').dataset.texture).toBe('false')
      fireEvent.click(screen.getByRole('button', { name: 'Show texture' }))
      expect(screen.getByTestId('viewer').dataset.texture).toBe('true')
    })

    it('enters sculpt mode with the toolbar and shortcuts, and leaves it again', async () => {
      mockOneJob()
      render(<App />)
      await screen.findByTestId('viewer')
      expect(screen.queryByRole('toolbar', { name: 'Sculpt tools' })).not.toBeInTheDocument()
      fireEvent.click(screen.getByRole('button', { name: /Sculpt/ }))
      expect(screen.getByRole('toolbar', { name: 'Sculpt tools' })).toBeInTheDocument()
      expect(screen.getByTestId('viewer').dataset.sculpt).toBe('true')
      fireEvent.keyDown(window, { key: '4' })
      expect(screen.getByRole('radio', { name: /Thin/ })).toHaveAttribute('aria-checked', 'true')
      fireEvent.click(screen.getByRole('button', { name: /Sculpt/ }))
      expect(screen.queryByRole('toolbar', { name: 'Sculpt tools' })).not.toBeInTheDocument()
      expect(screen.getByTestId('viewer').dataset.sculpt).toBe('false')
    })
  })
})
