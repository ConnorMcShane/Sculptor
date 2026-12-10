import { recordBytes } from './SculptMesh'
import type { SculptMesh, StrokeRecord } from './SculptMesh'

type Entry = { mesh: SculptMesh; record: StrokeRecord }

export type HistoryState = { canUndo: boolean; canRedo: boolean; strokes: number; bytes: number }

/**
 * Stroke-level undo and redo across the meshes of one sculpting session. Each
 * entry stores only the vertices a stroke moved, with their positions before
 * and after.
 */
export class SculptHistory {
  private undoStack: Entry[] = []
  private redoStack: Entry[] = []
  private listeners = new Set<() => void>()
  private state: HistoryState = { canUndo: false, canRedo: false, strokes: 0, bytes: 0 }

  push(mesh: SculptMesh, record: StrokeRecord | null) {
    if (!record) return
    this.undoStack.push({ mesh, record })
    this.redoStack = []
    this.changed()
  }

  /** Undo the last stroke; returns the mesh it changed, or null. */
  undo(): SculptMesh | null {
    const entry = this.undoStack.pop()
    if (!entry) return null
    entry.mesh.applyRecord(entry.record, 'before')
    this.redoStack.push(entry)
    this.changed()
    return entry.mesh
  }

  /** Redo the last undone stroke; returns the mesh it changed, or null. */
  redo(): SculptMesh | null {
    const entry = this.redoStack.pop()
    if (!entry) return null
    entry.mesh.applyRecord(entry.record, 'after')
    this.undoStack.push(entry)
    this.changed()
    return entry.mesh
  }

  clear() {
    this.undoStack = []
    this.redoStack = []
    this.changed()
  }

  /** Memory held by undo and redo records, in bytes. */
  bytes(): number {
    let total = 0
    for (const entry of this.undoStack) total += recordBytes(entry.record)
    for (const entry of this.redoStack) total += recordBytes(entry.record)
    return total
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  getState = () => this.state

  private changed() {
    this.state = {
      canUndo: this.undoStack.length > 0,
      canRedo: this.redoStack.length > 0,
      strokes: this.undoStack.length,
      bytes: this.bytes(),
    }
    for (const listener of this.listeners) listener()
  }
}
