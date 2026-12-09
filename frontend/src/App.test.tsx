import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import type { SetupStatus } from './api'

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
})
