import type { BrushKind, CentreMode, Falloff } from './SculptMesh'

export type BrushInfo = { kind: BrushKind; label: string; shortcut: string; tooltip: string }

export const BRUSHES: BrushInfo[] = [
  { kind: 'expand', label: 'Expand', shortcut: '1',
    tooltip: 'Expand (1): Pushes the surface out, in the direction the surface under the brush faces (like Blender\'s Draw brush).' },
  { kind: 'contract', label: 'Contract', shortcut: '2',
    tooltip: 'Contract (2): Pushes the surface in, against the direction the surface under the brush faces (like Blender\'s Draw brush with Ctrl).' },
  { kind: 'thicken', label: 'Thicken', shortcut: '3',
    tooltip: 'Thicken (3): Increases local surface thickness by moving vertices along their surface normals.' },
  { kind: 'thin', label: 'Thin', shortcut: '4',
    tooltip: 'Thin (4): Decreases local surface thickness by moving vertices against their surface normals.' },
  { kind: 'smooth', label: 'Smooth', shortcut: '5',
    tooltip: 'Smooth (5): Reduces bumps and surface irregularities while preserving the overall shape. Hold S to smooth with any brush.' },
  { kind: 'normalize', label: 'Normalize', shortcut: '6',
    tooltip: 'Normalize (6): Reduces variations in radial distance by moving vertices towards the local mean distance from the mesh centre.' },
]

export type SculptSettings = {
  brush: BrushKind
  /** Brush radius as a percentage of the model's bounding-box diagonal. */
  size: number
  /** 0 to 100. */
  strength: number
  falloff: Falloff
  centre: CentreMode
}

export const SIZE_MIN = 0.5
export const SIZE_MAX = 30
export const SIZE_STEP = 1.1
export const STRENGTH_STEP = 5

export const DEFAULT_SCULPT_SETTINGS: SculptSettings = {
  brush: 'expand', size: 5, strength: 50, falloff: 'smooth', centre: 'bounds',
}

export function clampSize(size: number) {
  return Math.round(Math.min(SIZE_MAX, Math.max(SIZE_MIN, size)) * 10) / 10
}

export function clampStrength(strength: number) {
  return Math.round(Math.min(100, Math.max(0, strength)))
}

/** Resize by a number of steps (positive grows); used by [ ], and Shift + scroll. */
export function stepSize(size: number, steps: number) {
  return clampSize(size * SIZE_STEP ** steps)
}

export const TOOLTIPS = {
  size: 'Brush size ([ and ], or Shift + scroll): radius of the area affected, as a percentage of the model size.',
  strength: 'Strength (- and +): how far each dab moves the surface.',
  falloff: 'Falloff: how influence fades from full at the brush centre to none at its edge. Smooth is gentle, Linear is even, Sharp concentrates on the centre.',
  centre: 'Centre: the point Normalize measures from. Bounds uses the centre of the model\'s bounding box; Origin uses the object origin.',
  undo: 'Undo the last stroke (Ctrl/Cmd + Z).',
  redo: 'Redo the last undone stroke (Ctrl/Cmd + Shift + Z).',
  reset: 'Reset: discard every stroke since sculpting began and restore the original mesh.',
  save: 'Save the sculpted model to this generation. The previous model is kept as model_before_sculpt.glb.',
}
