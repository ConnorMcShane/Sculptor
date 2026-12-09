import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { NumberField } from './NumberField'

function renderField(props: Partial<Parameters<typeof NumberField>[0]> = {}) {
  const onCommit = vi.fn()
  render(
    <NumberField id="field" value={12} min={4} max={40} integer onCommit={onCommit} {...props} />,
  )
  return { onCommit, input: screen.getByRole('spinbutton') as HTMLInputElement }
}

describe('NumberField', () => {
  it('commits a typed value on blur without clamping the first keystroke', async () => {
    const user = userEvent.setup()
    const { onCommit, input } = renderField()
    await user.clear(input)
    await user.type(input, '20')
    expect(onCommit).not.toHaveBeenCalled()
    await user.tab()
    expect(onCommit).toHaveBeenCalledTimes(1)
    expect(onCommit).toHaveBeenCalledWith(20)
    expect(input.value).toBe('20')
  })

  it('clamps values above the maximum', async () => {
    const user = userEvent.setup()
    const { onCommit, input } = renderField()
    await user.clear(input)
    await user.type(input, '99')
    await user.tab()
    expect(onCommit).toHaveBeenCalledWith(40)
    expect(input.value).toBe('40')
  })

  it('clamps values below the minimum', async () => {
    const user = userEvent.setup()
    const { onCommit, input } = renderField()
    await user.clear(input)
    await user.type(input, '1')
    await user.tab()
    expect(onCommit).toHaveBeenCalledWith(4)
    expect(input.value).toBe('4')
  })

  it('reverts an empty or non-numeric entry without committing', async () => {
    const user = userEvent.setup()
    const { onCommit, input } = renderField()
    await user.clear(input)
    await user.type(input, 'abc')
    await user.tab()
    expect(onCommit).not.toHaveBeenCalled()
    expect(input.value).toBe('12')
  })

  it('keeps fractional values for guidance fields', async () => {
    const user = userEvent.setup()
    const { onCommit, input } = renderField({ min: 0, max: 20, step: 0.5, integer: false, value: 7.5 })
    await user.clear(input)
    await user.type(input, '7.25')
    await user.tab()
    expect(onCommit).toHaveBeenCalledWith(7.25)
  })
})
