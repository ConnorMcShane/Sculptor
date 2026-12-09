import { useEffect, useState } from 'react'
import type { KeyboardEvent } from 'react'

type NumberFieldProps = {
  id: string
  value: number
  min: number
  max: number
  step?: number
  integer?: boolean
  onCommit: (value: number) => void
}

// A number input that lets the user type freely. The value is clamped and
// committed on blur or Enter, so typing "20" into a field with min 4 is not
// clamped to 4 on the first keystroke.
export function NumberField({ id, value, min, max, step = 1, integer = false, onCommit }: NumberFieldProps) {
  const [text, setText] = useState(String(value))

  useEffect(() => {
    setText(String(value))
  }, [value])

  function commit() {
    const parsed = Number(text.trim())
    if (text.trim() === '' || Number.isNaN(parsed)) {
      setText(String(value))
      return
    }
    const rounded = integer ? Math.round(parsed) : parsed
    const clamped = Math.min(max, Math.max(min, rounded))
    setText(String(clamped))
    if (clamped !== value) onCommit(clamped)
  }

  function handleKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === 'Enter') {
      commit()
      event.currentTarget.blur()
    } else if (event.key === 'Escape') {
      setText(String(value))
      event.currentTarget.blur()
    }
  }

  return (
    <input
      id={id}
      type="number"
      min={min}
      max={max}
      step={step}
      value={text}
      onChange={(event) => setText(event.target.value)}
      onBlur={commit}
      onKeyDown={handleKeyDown}
    />
  )
}
