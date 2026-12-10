import { fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { SculptToolbar } from '../components/SculptToolbar'
import { BRUSHES, DEFAULT_SCULPT_SETTINGS, SIZE_MAX, SIZE_MIN, TOOLTIPS } from './brushes'
import type { SculptSettings } from './brushes'
import { useSculptShortcuts } from './useSculptShortcuts'

function Harness({ enabled = true, onUndo = vi.fn(), onRedo = vi.fn() }: {
  enabled?: boolean
  onUndo?: () => void
  onRedo?: () => void
}) {
  const [settings, setSettings] = useState<SculptSettings>(DEFAULT_SCULPT_SETTINGS)
  useSculptShortcuts({ enabled, setSettings, onUndo, onRedo })
  return (
    <div>
      <output data-testid="brush">{settings.brush}</output>
      <output data-testid="size">{settings.size}</output>
      <output data-testid="strength">{settings.strength}</output>
      <input aria-label="Name" type="text" />
      <input aria-label="Count" type="number" />
      <input aria-label="Slider" type="range" />
      <textarea aria-label="Notes" />
    </div>
  )
}

const key = (k: string, init: KeyboardEventInit = {}, target: Element | Window = window) =>
  fireEvent.keyDown(target, { key: k, ...init })

describe('sculpt shortcuts', () => {
  it('1 to 6 select the brushes', () => {
    render(<Harness />)
    const expected = ['expand', 'contract', 'thicken', 'thin', 'smooth', 'normalize']
    expected.forEach((brush, k) => {
      key(String(k + 1))
      expect(screen.getByTestId('brush')).toHaveTextContent(brush)
    })
  })

  it('[ and ] resize within bounds; - and + change strength in steps of 5', () => {
    render(<Harness />)
    key(']')
    expect(Number(screen.getByTestId('size').textContent)).toBeCloseTo(5.5)
    key('[')
    key('[')
    expect(Number(screen.getByTestId('size').textContent)).toBeCloseTo(4.5)
    for (let k = 0; k < 80; k++) key(']')
    expect(Number(screen.getByTestId('size').textContent)).toBe(SIZE_MAX)
    for (let k = 0; k < 120; k++) key('[')
    expect(Number(screen.getByTestId('size').textContent)).toBe(SIZE_MIN)

    key('+')
    expect(screen.getByTestId('strength')).toHaveTextContent('55')
    key('=')
    expect(screen.getByTestId('strength')).toHaveTextContent('60')
    key('-')
    key('-')
    key('-')
    expect(screen.getByTestId('strength')).toHaveTextContent('45')
    for (let k = 0; k < 30; k++) key('-')
    expect(screen.getByTestId('strength')).toHaveTextContent('0')
  })

  it('Ctrl/Cmd + Z undoes and Ctrl/Cmd + Shift + Z redoes, without the browser default', () => {
    const onUndo = vi.fn()
    const onRedo = vi.fn()
    render(<Harness onUndo={onUndo} onRedo={onRedo} />)
    const ctrl = new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, cancelable: true })
    window.dispatchEvent(ctrl)
    expect(ctrl.defaultPrevented).toBe(true)
    key('z', { metaKey: true })
    key('Z', { metaKey: true, shiftKey: true })
    key('z', { ctrlKey: true, shiftKey: true })
    expect(onUndo).toHaveBeenCalledTimes(2)
    expect(onRedo).toHaveBeenCalledTimes(2)
  })

  it('holding S switches to Smooth and releasing returns to the previous brush', () => {
    render(<Harness />)
    key('3')
    key('s')
    expect(screen.getByTestId('brush')).toHaveTextContent('smooth')
    key('s', { repeat: true })
    expect(screen.getByTestId('brush')).toHaveTextContent('smooth')
    fireEvent.keyUp(window, { key: 's' })
    expect(screen.getByTestId('brush')).toHaveTextContent('thicken')
  })

  it('a brush picked while S is held is kept on release', () => {
    render(<Harness />)
    key('1')
    key('s')
    key('6')
    fireEvent.keyUp(window, { key: 's' })
    expect(screen.getByTestId('brush')).toHaveTextContent('normalize')
  })

  it('does not fire while typing in text fields, but does over a slider', () => {
    const onUndo = vi.fn()
    render(<Harness onUndo={onUndo} />)
    for (const label of ['Name', 'Count', 'Notes']) {
      const field = screen.getByLabelText(label)
      key('4', {}, field)
      key(']', {}, field)
      key('s', {}, field)
      key('z', { metaKey: true }, field)
    }
    expect(screen.getByTestId('brush')).toHaveTextContent('expand')
    expect(screen.getByTestId('size')).toHaveTextContent('5')
    expect(onUndo).not.toHaveBeenCalled()
    key('4', {}, screen.getByLabelText('Slider'))
    expect(screen.getByTestId('brush')).toHaveTextContent('thin')
  })

  it('does nothing outside sculpt mode', () => {
    const onUndo = vi.fn()
    render(<Harness enabled={false} onUndo={onUndo} />)
    key('4')
    key('z', { metaKey: true })
    expect(screen.getByTestId('brush')).toHaveTextContent('expand')
    expect(onUndo).not.toHaveBeenCalled()
  })
})

describe('SculptToolbar', () => {
  function ToolbarHarness(props: { canUndo?: boolean; modified?: boolean; onReset?: () => void }) {
    const [settings, setSettings] = useState<SculptSettings>(DEFAULT_SCULPT_SETTINGS)
    return (
      <SculptToolbar
        settings={settings}
        setSettings={setSettings}
        history={{ canUndo: props.canUndo ?? false, canRedo: false, strokes: 0, bytes: 0 }}
        modified={props.modified ?? false}
        saving={false}
        onUndo={vi.fn()}
        onRedo={vi.fn()}
        onReset={props.onReset ?? vi.fn()}
        onSave={vi.fn()}
      />
    )
  }

  it('shows all six brushes with names, shortcuts, tooltips and an active state', () => {
    render(<ToolbarHarness />)
    const radios = screen.getAllByRole('radio')
    expect(radios).toHaveLength(6)
    BRUSHES.forEach((brush, k) => {
      expect(radios[k]).toHaveTextContent(brush.label)
      expect(radios[k]).toHaveTextContent(brush.shortcut)
      expect(radios[k]).toHaveAttribute('title', brush.tooltip)
      expect(radios[k].querySelector('svg')).not.toBeNull()
    })
    expect(radios[0]).toHaveAttribute('aria-checked', 'true')
    fireEvent.click(screen.getByRole('radio', { name: /Normalize/ }))
    expect(screen.getByRole('radio', { name: /Normalize/ })).toHaveAttribute('aria-checked', 'true')
    expect(radios[0]).toHaveAttribute('aria-checked', 'false')
  })

  it('size, strength and falloff controls update, keep settings across brushes, and have tooltips', () => {
    render(<ToolbarHarness />)
    fireEvent.change(screen.getByLabelText('Brush size'), { target: { value: '12.3' } })
    fireEvent.change(screen.getByLabelText('Strength'), { target: { value: '80' } })
    fireEvent.change(screen.getByLabelText('Falloff'), { target: { value: 'sharp' } })
    fireEvent.click(screen.getByRole('radio', { name: /Thin/ }))
    expect(screen.getByText('12.3%')).toBeInTheDocument()
    expect(screen.getByText('80%')).toBeInTheDocument()
    expect(screen.getByLabelText('Falloff')).toHaveValue('sharp')
    expect(screen.getByText('Brush size').closest('label')).toHaveAttribute('title', TOOLTIPS.size)
    expect(screen.getByText('Strength').closest('label')).toHaveAttribute('title', TOOLTIPS.strength)
    expect(screen.getByText('Falloff').closest('label')).toHaveAttribute('title', TOOLTIPS.falloff)
    expect(screen.getByLabelText('Undo')).toHaveAttribute('title', TOOLTIPS.undo)
    expect(screen.getByLabelText('Redo')).toHaveAttribute('title', TOOLTIPS.redo)
    expect(screen.getByLabelText('Reset')).toHaveAttribute('title', TOOLTIPS.reset)
  })

  it('enables undo and reset only when there is something to undo or reset', () => {
    const { rerender } = render(<ToolbarHarness />)
    expect(screen.getByLabelText('Undo')).toBeDisabled()
    expect(screen.getByLabelText('Reset')).toBeDisabled()
    const onReset = vi.fn()
    rerender(<ToolbarHarness canUndo modified onReset={onReset} />)
    expect(screen.getByLabelText('Undo')).toBeEnabled()
    fireEvent.click(screen.getByLabelText('Reset'))
    expect(onReset).toHaveBeenCalled()
  })
})
