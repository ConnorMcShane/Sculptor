import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { ImageCropper } from './ImageCropper'

function loadImage(width: number, height: number) {
  const img = screen.getByRole('dialog').querySelector('img') as HTMLImageElement
  Object.defineProperty(img, 'naturalWidth', { value: width })
  Object.defineProperty(img, 'naturalHeight', { value: height })
  fireEvent.load(img)
}

describe('ImageCropper', () => {
  it('starts with the full image and clamps numeric edits to the image bounds', () => {
    render(<ImageCropper src="blob:test" fileName="angel.png" onCancel={vi.fn()} onApply={vi.fn()} />)
    loadImage(1024, 1536)

    expect(screen.getByText('of 1024 × 1536')).toBeInTheDocument()
    const width = screen.getByLabelText('Width')
    expect(width).toHaveValue(1024)

    fireEvent.change(width, { target: { value: '5000' } })
    expect(width).toHaveValue(1024)

    fireEvent.change(width, { target: { value: '10' } })
    expect(width).toHaveValue(64)
  })

  it('fits an aspect preset inside the image and keeps its ratio', () => {
    render(<ImageCropper src="blob:test" fileName="angel.png" onCancel={vi.fn()} onApply={vi.fn()} />)
    loadImage(1024, 1536)

    fireEvent.click(screen.getByRole('button', { name: '1:1' }))
    expect(screen.getByLabelText('Width')).toHaveValue(1024)
    expect(screen.getByLabelText('Height')).toHaveValue(1024)
    expect(screen.getByLabelText('Y')).toHaveValue(256)
  })

  it('calls onCancel without applying', () => {
    const onCancel = vi.fn()
    const onApply = vi.fn()
    render(<ImageCropper src="blob:test" fileName="angel.png" onCancel={onCancel} onApply={onApply} />)
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onCancel).toHaveBeenCalled()
    expect(onApply).not.toHaveBeenCalled()
  })

  it('in select mode returns the dragged box in natural image pixels', () => {
    const onSelect = vi.fn()
    render(<ImageCropper mode="select" src="blob:test" fileName="angel.png" onCancel={vi.fn()} onSelect={onSelect} />)
    loadImage(1000, 500)
    const stage = screen.getByRole('dialog').querySelector('.crop-stage') as HTMLDivElement
    // Displayed at half size: 500 px wide on screen for 1000 natural px.
    stage.getBoundingClientRect = () => ({ width: 500, height: 250, x: 0, y: 0, top: 0, left: 0, right: 500, bottom: 250, toJSON: () => ({}) })
    stage.setPointerCapture = vi.fn()
    const box = stage.querySelector('.crop-box') as HTMLDivElement

    // Starts as a centred box a third of the shorter side.
    expect(screen.getByLabelText('Width')).toHaveValue(167)
    fireEvent.pointerDown(box, { clientX: 100, clientY: 100, pointerId: 1 })
    fireEvent.pointerMove(stage, { clientX: 110, clientY: 105, pointerId: 1 })
    fireEvent.pointerUp(stage, { pointerId: 1 })
    fireEvent.click(screen.getByRole('button', { name: 'Refine this region' }))

    expect(onSelect).toHaveBeenCalledWith([437, 177, 604, 344])
  })

  it('in select mode refuses a region over 80% of the image', () => {
    const onSelect = vi.fn()
    render(<ImageCropper mode="select" src="blob:test" fileName="angel.png" onCancel={vi.fn()} onSelect={onSelect} />)
    loadImage(1000, 500)
    fireEvent.change(screen.getByLabelText('X'), { target: { value: '0' } })
    fireEvent.change(screen.getByLabelText('Y'), { target: { value: '0' } })
    fireEvent.change(screen.getByLabelText('Width'), { target: { value: '1000' } })
    fireEvent.change(screen.getByLabelText('Height'), { target: { value: '500' } })

    expect(screen.getByText(/at most 80% of the image/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Refine this region' })).toBeDisabled()
  })
})
