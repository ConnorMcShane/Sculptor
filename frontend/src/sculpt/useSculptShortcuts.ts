import { useEffect, useRef } from 'react'
import type { Dispatch, SetStateAction } from 'react'
import { BRUSHES, STRENGTH_STEP, clampStrength, stepSize } from './brushes'
import type { SculptSettings } from './brushes'
import type { BrushKind } from './SculptMesh'

/** True when the key event comes from a place the user types into. */
export function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  if (target.isContentEditable) return true
  const tag = target.tagName
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true
  if (tag !== 'INPUT') return false
  // Range sliders and buttons do not take text; shortcuts still apply.
  const type = (target as HTMLInputElement).type
  return !['range', 'checkbox', 'radio', 'button', 'submit', 'reset'].includes(type)
}

/**
 * Sculpt-mode keyboard shortcuts: 1-6 brushes, [ ] size, - + strength,
 * Ctrl/Cmd+Z undo, Ctrl/Cmd+Shift+Z redo, and hold S to smooth temporarily.
 */
export function useSculptShortcuts({
  enabled,
  setSettings,
  onUndo,
  onRedo,
}: {
  enabled: boolean
  setSettings: Dispatch<SetStateAction<SculptSettings>>
  onUndo: () => void
  onRedo: () => void
}) {
  const held = useRef<{ previous: BrushKind } | null>(null)
  const actions = useRef({ onUndo, onRedo })
  useEffect(() => {
    actions.current = { onUndo, onRedo }
  }, [onUndo, onRedo])

  useEffect(() => {
    if (!enabled) return
    const release = () => {
      const hold = held.current
      if (!hold) return
      held.current = null
      // Only switch back if the user has not picked another brush meanwhile.
      setSettings((current) => (current.brush === 'smooth' ? { ...current, brush: hold.previous } : current))
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (isTypingTarget(event.target)) return
      const command = event.metaKey || event.ctrlKey
      const key = event.key
      if (command && !event.altKey && key.toLowerCase() === 'z') {
        event.preventDefault()
        if (event.shiftKey) actions.current.onRedo()
        else actions.current.onUndo()
        return
      }
      if (command || event.altKey) return
      const brush = BRUSHES.find((item) => item.shortcut === key)
      if (brush) {
        event.preventDefault()
        held.current = null
        setSettings((current) => ({ ...current, brush: brush.kind }))
      } else if (key === '[' || key === ']') {
        event.preventDefault()
        setSettings((current) => ({ ...current, size: stepSize(current.size, key === ']' ? 1 : -1) }))
      } else if (key === '-' || key === '_' || key === '+' || key === '=') {
        event.preventDefault()
        const step = key === '-' || key === '_' ? -STRENGTH_STEP : STRENGTH_STEP
        setSettings((current) => ({ ...current, strength: clampStrength(current.strength + step) }))
      } else if (key.toLowerCase() === 's' && !event.shiftKey) {
        event.preventDefault()
        if (event.repeat || held.current) return
        setSettings((current) => {
          if (current.brush === 'smooth') return current
          held.current = { previous: current.brush }
          return { ...current, brush: 'smooth' }
        })
      }
    }
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.key.toLowerCase() === 's') release()
    }
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    window.addEventListener('blur', release)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
      window.removeEventListener('blur', release)
      release()
    }
  }, [enabled, setSettings])
}
