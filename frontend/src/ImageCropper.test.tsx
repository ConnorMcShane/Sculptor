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
})
