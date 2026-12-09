import { useRef, useState } from 'react'
import type { PointerEvent as ReactPointerEvent } from 'react'

type Rect = { x: number; y: number; w: number; h: number }
type Handle = 'nw' | 'ne' | 'sw' | 'se' | 'n' | 's' | 'e' | 'w' | 'move'
type Aspect = 'free' | '1:1' | '3:4' | '2:3' | '4:5'

const ASPECTS: Record<Aspect, number | null> = {
  free: null,
  '1:1': 1,
  '3:4': 3 / 4,
  '2:3': 2 / 3,
  '4:5': 4 / 5,
}
const MIN_SIZE = 64
// The backend refuses a region covering more than this share of the image.
const MAX_SELECT_SHARE = 0.8

export type Box = [number, number, number, number]

type Props = {
  src: string
  fileName: string
  onCancel: () => void
  onApply?: (file: File) => void
  /** 'crop' returns a cropped file; 'select' returns the box in natural image pixels. */
  mode?: 'crop' | 'select'
  onSelect?: (box: Box) => void
}

export function ImageCropper({ src, fileName, onCancel, onApply, mode = 'crop', onSelect }: Props) {
  const selecting = mode === 'select'
  const imageRef = useRef<HTMLImageElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null)
  const [rect, setRect] = useState<Rect | null>(null)
  const [aspect, setAspect] = useState<Aspect>('free')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const drag = useRef<{ handle: Handle; startX: number; startY: number; start: Rect; scale: number } | null>(null)

  function clampRect(r: Rect, bounds: { w: number; h: number }): Rect {
    const minW = Math.min(MIN_SIZE, bounds.w)
    const minH = Math.min(MIN_SIZE, bounds.h)
    const w = Math.min(Math.max(r.w, minW), bounds.w)
    const h = Math.min(Math.max(r.h, minH), bounds.h)
    const x = Math.min(Math.max(r.x, 0), bounds.w - w)
    const y = Math.min(Math.max(r.y, 0), bounds.h - h)
    return { x: Math.round(x), y: Math.round(y), w: Math.round(w), h: Math.round(h) }
  }

  function fitAspect(a: number | null, bounds: { w: number; h: number }): Rect {
    if (a === null) return { x: 0, y: 0, w: bounds.w, h: bounds.h }
    let w = bounds.w
    let h = w / a
    if (h > bounds.h) {
      h = bounds.h
      w = h * a
    }
    return clampRect({ x: (bounds.w - w) / 2, y: (bounds.h - h) / 2, w, h }, bounds)
  }

  // A selection starts as a centred box a third of the shorter side; a crop starts as the whole image.
  function initialRect(a: number | null, bounds: { w: number; h: number }): Rect {
    if (!selecting) return fitAspect(a, bounds)
    const side = Math.min(bounds.w, bounds.h) / 3
    const w = a === null ? side : side * Math.min(a, 1)
    const h = a === null ? side : w / a
    return clampRect({ x: (bounds.w - w) / 2, y: (bounds.h - h) / 2, w, h }, bounds)
  }

  function onLoad() {
    const img = imageRef.current
    if (!img) return
    const bounds = { w: img.naturalWidth, h: img.naturalHeight }
    setNatural(bounds)
    setRect(initialRect(ASPECTS.free, bounds))
  }

  function chooseAspect(next: Aspect) {
    setAspect(next)
    if (natural) setRect(initialRect(ASPECTS[next], natural))
  }

  function resize(start: Rect, handle: Handle, dx: number, dy: number, bounds: { w: number; h: number }): Rect {
    if (handle === 'move') {
      return clampRect({ ...start, x: start.x + dx, y: start.y + dy }, bounds)
    }
    let left = start.x
    let right = start.x + start.w
    let top = start.y
    let bottom = start.y + start.h
    if (handle.includes('e')) right = start.x + start.w + dx
    if (handle.includes('w')) left = start.x + dx
    if (handle.includes('s')) bottom = start.y + start.h + dy
    if (handle.includes('n')) top = start.y + dy

    const a = ASPECTS[aspect]
    if (a !== null) {
      const horizontal = handle.includes('e') || handle.includes('w')
      const vertical = handle.includes('n') || handle.includes('s')
      let w = right - left
      let h = bottom - top
      if (horizontal && vertical) h = w / a
      else if (horizontal) h = w / a
      else w = h * a
      if (handle.includes('w')) left = right - w
      else right = left + w
      if (handle.includes('n')) top = bottom - h
      else bottom = top + h
    }
    const next = { x: left, y: top, w: right - left, h: bottom - top }
    // Keep normalised: dragging past the opposite edge is clamped rather than flipped.
    next.w = Math.max(next.w, 1)
    next.h = Math.max(next.h, 1)
    return clampRect(next, bounds)
  }

  function startDrag(handle: Handle, event: ReactPointerEvent) {
    if (!rect || !natural || !stageRef.current) return
    event.preventDefault()
    event.stopPropagation()
    stageRef.current.setPointerCapture(event.pointerId)
    const displayed = stageRef.current.getBoundingClientRect().width
    drag.current = {
      handle,
      startX: event.clientX,
      startY: event.clientY,
      start: rect,
      scale: natural.w / displayed,
    }
  }

  function moveDrag(event: ReactPointerEvent) {
    const current = drag.current
    if (!current || !natural) return
    const dx = (event.clientX - current.startX) * current.scale
    const dy = (event.clientY - current.startY) * current.scale
    setRect(resize(current.start, current.handle, Math.round(dx), Math.round(dy), natural))
  }

  function endDrag() {
    drag.current = null
  }

  function setField(key: keyof Rect, value: number) {
    if (!rect || !natural || Number.isNaN(value)) return
    setRect(clampRect({ ...rect, [key]: value }, natural))
  }

  const tooLarge = selecting && !!rect && !!natural && rect.w * rect.h > MAX_SELECT_SHARE * natural.w * natural.h

  async function apply() {
    const img = imageRef.current
    if (!rect || !img) return
    if (selecting) {
      if (!tooLarge) onSelect?.([rect.x, rect.y, rect.x + rect.w, rect.y + rect.h])
      return
    }
    setBusy(true)
    setError(null)
    try {
      const canvas = document.createElement('canvas')
      canvas.width = rect.w
      canvas.height = rect.h
      const context = canvas.getContext('2d')
      if (!context) throw new Error('Could not prepare the crop.')
      context.drawImage(img, rect.x, rect.y, rect.w, rect.h, 0, 0, rect.w, rect.h)
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
      if (!blob) throw new Error('Could not encode the cropped image.')
      const base = fileName.replace(/\.[^.]+$/, '')
      onApply?.(new File([blob], `${base}-crop.png`, { type: 'image/png' }))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Crop failed.')
    } finally {
      setBusy(false)
    }
  }

  const scaleX = natural ? 100 / natural.w : 0
  const scaleY = natural ? 100 / natural.h : 0

  return (
    <div className="crop-backdrop" role="dialog" aria-modal="true" aria-label={selecting ? 'Select a region' : 'Crop image'}>
      <div className="crop-dialog">
        <header>
          <b>{selecting ? 'Select a region to refine' : 'Crop image'}</b>
          <span>
            {selecting
              ? 'Box the area to rebuild in more detail, such as a face. Keep it snug around the feature.'
              : 'Drag the box or its corners. Faces read best when they fill more of the frame.'}
          </span>
        </header>
        <div className="crop-stage-wrap">
          <div
            className="crop-stage"
            ref={stageRef}
            onPointerMove={moveDrag}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
          >
            <img ref={imageRef} src={src} alt="" onLoad={onLoad} draggable={false} />
            {rect && natural && (
              <>
                <div
                  className="crop-box"
                  style={{
                    left: `${rect.x * scaleX}%`,
                    top: `${rect.y * scaleY}%`,
                    width: `${rect.w * scaleX}%`,
                    height: `${rect.h * scaleY}%`,
                  }}
                  onPointerDown={(event) => startDrag('move', event)}
                >
                  {(['nw', 'ne', 'sw', 'se', 'n', 's', 'e', 'w'] as Handle[]).map((handle) => (
                    <span
                      key={handle}
                      className={`crop-handle crop-handle-${handle}`}
                      onPointerDown={(event) => startDrag(handle, event)}
                    />
                  ))}
                </div>
              </>
            )}
          </div>
        </div>
        {rect && natural && (
          <div className="crop-controls">
            <div className="crop-aspects" role="group" aria-label="Aspect ratio">
              {(Object.keys(ASPECTS) as Aspect[]).map((option) => (
                <button
                  key={option}
                  className={option === aspect ? 'active' : ''}
                  onClick={() => chooseAspect(option)}
                >
                  {option === 'free' ? 'Free' : option}
                </button>
              ))}
            </div>
            <div className="crop-fields">
              {(['x', 'y', 'w', 'h'] as (keyof Rect)[]).map((key) => (
                <label key={key}>
                  {key === 'w' ? 'Width' : key === 'h' ? 'Height' : key.toUpperCase()}
                  <input
                    type="number"
                    min={0}
                    value={rect[key]}
                    onChange={(event) => setField(key, Number(event.target.value))}
                  />
                </label>
              ))}
              <span className="crop-source">of {natural.w} × {natural.h}</span>
            </div>
          </div>
        )}
        {error && <p className="field-error">{error}</p>}
        {tooLarge && <p className="field-error">Choose a smaller region: at most 80% of the image.</p>}
        <footer>
          <button className="button" onClick={() => natural && setRect(initialRect(ASPECTS[aspect], natural))}>
            Reset box
          </button>
          <button className="button" onClick={onCancel}>
            Cancel
          </button>
          <button className="button button-primary" disabled={!rect || busy || tooLarge} onClick={apply}>
            {selecting ? 'Refine this region' : busy ? 'Cropping…' : 'Apply crop'}
          </button>
        </footer>
      </div>
    </div>
  )
}
