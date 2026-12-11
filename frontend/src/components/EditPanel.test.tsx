import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { EditList, EditVersion, GenerationJob } from '../api'
import { EditPanel, editPreviewLabel } from './EditPanel'

const job = { id: 'job1', kind: 'shape' } as unknown as GenerationJob

function version(overrides: Partial<EditVersion> = {}): EditVersion {
  return {
    number: 1,
    instruction: 'make it taller',
    pick: null,
    status: 'ready',
    note: 'Stretched the model upward.',
    tool_calls: [],
    texture: 'baked',
    untextured_area_pct: 12.4,
    self_check: [{ round: 1, verdict: 'YES', reason: '' }],
    located: [],
    size_mm_before: { x: 40, y: 40, z: 40 },
    size_mm_after: { x: 40, y: 80, z: 40 },
    created_at: '2026-01-01T00:00:00Z',
    ...overrides,
  }
}

type Routes = {
  list?: EditList
  onCreate?: (body: unknown) => void
  onAccept?: () => void
}

// Stubs fetch by method and path so each test states only what the panel should get back.
function stubApi(routes: Routes = {}) {
  const calls: { method: string; path: string; body: unknown }[] = []
  let list: EditList = routes.list ?? { versions: [], pending: [], accepted: null }
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = String(input)
    const method = init?.method ?? 'GET'
    const body = init?.body ? JSON.parse(String(init.body)) : undefined
    calls.push({ method, path, body })
    const json = (value: unknown) =>
      new Response(JSON.stringify(value), { status: 200, headers: { 'Content-Type': 'application/json' } })
    if (method === 'GET' && path === '/api/jobs/job1/edits') return json(list)
    if (method === 'POST' && path === '/api/jobs/job1/edits') {
      routes.onCreate?.(body)
      return json(job)
    }
    if (method === 'POST' && path.endsWith('/accept')) {
      routes.onAccept?.()
      return json(job)
    }
    return new Response('not found', { status: 404 })
  })
  vi.stubGlobal('fetch', fetchMock)
  return {
    calls,
    setList(next: EditList) {
      list = next
    },
  }
}

function renderPanel(overrides: Partial<ComponentProps<typeof EditPanel>> = {}) {
  const props: ComponentProps<typeof EditPanel> = {
    job,
    pick: null,
    onPickChange: vi.fn(),
    previewing: null,
    onPreview: vi.fn(),
    onChanged: vi.fn(),
    ...overrides,
  }
  render(<EditPanel {...props} />)
  return props
}

beforeEach(() => {
  vi.useRealTimers()
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('EditPanel', () => {
  it('sends the instruction and leaves the picked point out unless ticked', async () => {
    const api = stubApi()
    renderPanel({ pick: { centre: [0.1, 0.2, 0.3], radius: 0.08 } })
    await waitFor(() => expect(api.calls.some((c) => c.method === 'GET')).toBe(true))

    const box = screen.getByLabelText('Instruction')
    fireEvent.change(box, { target: { value: 'round the top' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))

    await waitFor(() => expect(api.calls.some((c) => c.method === 'POST')).toBe(true))
    const post = api.calls.find((c) => c.method === 'POST')
    expect(post?.body).toEqual({ vision: true, instruction: 'round the top' })
  })

  it('posts the pick when the checkbox is ticked', async () => {
    const api = stubApi()
    renderPanel({ pick: { centre: [0.1, 0.2, 0.3], radius: 0.08 } })
    await waitFor(() => expect(api.calls.some((c) => c.method === 'GET')).toBe(true))

    fireEvent.change(screen.getByLabelText('Instruction'), { target: { value: 'smooth this' } })
    fireEvent.click(screen.getByRole('checkbox', { name: /Use picked point/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))

    await waitFor(() => expect(api.calls.some((c) => c.method === 'POST')).toBe(true))
    const post = api.calls.find((c) => c.method === 'POST')
    expect(post?.body).toEqual({
      vision: true,
      instruction: 'smooth this',
      pick: { centre: [0.1, 0.2, 0.3], radius: 0.08 },
    })
  })

  it('sends on Enter but inserts a newline on Shift+Enter', async () => {
    const api = stubApi()
    renderPanel()
    await waitFor(() => expect(api.calls.some((c) => c.method === 'GET')).toBe(true))

    const box = screen.getByLabelText('Instruction')
    fireEvent.change(box, { target: { value: 'add a base' } })
    fireEvent.keyDown(box, { key: 'Enter', shiftKey: true })
    expect(api.calls.some((c) => c.method === 'POST')).toBe(false)

    fireEvent.keyDown(box, { key: 'Enter' })
    await waitFor(() => expect(api.calls.some((c) => c.method === 'POST')).toBe(true))
  })

  it('shows the note and the texture badge for a version', async () => {
    stubApi({ list: { versions: [version()], pending: [], accepted: null } })
    renderPanel()

    const row = await waitFor(() => {
      const el = document.querySelector('[data-version="1"]')
      expect(el).not.toBeNull()
      return el as HTMLElement
    })
    expect(within(row).getByText('Stretched the model upward.')).toBeInTheDocument()
    expect(within(row).getByText('texture re-baked, 12% plain colour')).toBeInTheDocument()
    expect(within(row).getByText('40 × 40 × 40 mm → 40 × 80 × 40 mm')).toBeInTheDocument()
  })

  it('says the texture was kept when a change was patched onto it', async () => {
    stubApi({ list: { versions: [version({ texture: 'patched', untextured_area_pct: 0.4 })], pending: [],
      accepted: null } })
    renderPanel()

    const row = await waitFor(() => {
      const el = document.querySelector('[data-version="1"]')
      expect(el).not.toBeNull()
      return el as HTMLElement
    })
    expect(within(row).getByText('texture kept, <1% new plain colour')).toBeInTheDocument()
    expect(within(row).queryByText(/re-baked/)).toBeNull()
  })

  it('accepts a version through the endpoint and then reloads and notifies the parent', async () => {
    const api = stubApi({
      list: { versions: [version()], pending: [], accepted: null },
      onAccept: () => undefined,
    })
    const props = renderPanel()

    const row = await waitFor(() => {
      const el = document.querySelector('[data-version="1"]')
      expect(el).not.toBeNull()
      return el as HTMLElement
    })
    const listsBefore = api.calls.filter((c) => c.method === 'GET').length
    fireEvent.click(within(row).getByRole('button', { name: 'Accept' }))

    await waitFor(() => expect(props.onChanged).toHaveBeenCalledTimes(1))
    expect(api.calls.some((c) => c.method === 'POST' && c.path === '/api/jobs/job1/edits/1/accept')).toBe(true)
    expect(api.calls.filter((c) => c.method === 'GET').length).toBeGreaterThan(listsBefore)
  })

  it('turns on preview for a ready version and reports the preview label', async () => {
    stubApi({ list: { versions: [version({ number: 3 })], pending: [], accepted: null } })
    const props = renderPanel()

    const row = await waitFor(() => {
      const el = document.querySelector('[data-version="3"]')
      expect(el).not.toBeNull()
      return el as HTMLElement
    })
    fireEvent.click(within(row).getByRole('button', { name: 'Preview' }))
    expect(props.onPreview).toHaveBeenCalledWith(3)
    expect(editPreviewLabel(3)).toBe('Previewing v003, not saved')
  })

  it('shows Stop preview on the version being previewed', async () => {
    stubApi({ list: { versions: [version({ number: 2 })], pending: [], accepted: null } })
    renderPanel({ previewing: 2 })

    const row = await waitFor(() => {
      const el = document.querySelector('[data-version="2"]')
      expect(el).not.toBeNull()
      return el as HTMLElement
    })
    const button = within(row).getByRole('button', { name: 'Stop preview' })
    expect(button).toHaveAttribute('aria-pressed', 'true')
  })

  it('does not offer Accept or Preview for a failed version and shows the error', async () => {
    stubApi({
      list: {
        versions: [version({ status: 'failed', error: 'The model could not be edited.', texture: 'none' })],
        pending: [],
        accepted: null,
      },
    })
    renderPanel()

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('The model could not be edited.')
    expect(screen.queryByRole('button', { name: 'Accept' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Preview' })).toBeNull()
  })
})
