import type { Dispatch, SetStateAction } from 'react'
import {
  ArrowDownToLine,
  ArrowUpFromLine,
  CircleDashed,
  Expand,
  LoaderCircle,
  Redo2,
  RotateCcw,
  Save,
  Shrink,
  Undo2,
  WavesHorizontal,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { BRUSHES, SIZE_MAX, SIZE_MIN, TOOLTIPS, clampSize, clampStrength } from '../sculpt/brushes'
import type { SculptSettings } from '../sculpt/brushes'
import type { BrushKind, CentreMode, Falloff } from '../sculpt/SculptMesh'
import type { HistoryState } from '../sculpt/history'

const ICONS: Record<BrushKind, LucideIcon> = {
  expand: Expand,
  contract: Shrink,
  thicken: ArrowUpFromLine,
  thin: ArrowDownToLine,
  smooth: WavesHorizontal,
  normalize: CircleDashed,
}

export function SculptToolbar({
  settings,
  setSettings,
  history,
  modified,
  saving,
  onUndo,
  onRedo,
  onReset,
  onSave,
}: {
  settings: SculptSettings
  setSettings: Dispatch<SetStateAction<SculptSettings>>
  history: HistoryState
  modified: boolean
  saving: boolean
  onUndo: () => void
  onRedo: () => void
  onReset: () => void
  onSave: () => void
}) {
  const update = <Key extends keyof SculptSettings>(key: Key, value: SculptSettings[Key]) =>
    setSettings((current) => ({ ...current, [key]: value }))

  return (
    <div className="sculpt-toolbar" role="toolbar" aria-label="Sculpt tools">
      <span className="sculpt-title">SCULPT</span>
      <div className="sculpt-brushes" role="radiogroup" aria-label="Brush">
        {BRUSHES.map((brush) => {
          const Icon = ICONS[brush.kind]
          const active = settings.brush === brush.kind
          return (
            <button
              key={brush.kind}
              role="radio"
              aria-checked={active}
              className={`sculpt-brush ${active ? 'active' : ''}`}
              title={brush.tooltip}
              onClick={() => update('brush', brush.kind)}
            >
              <Icon size={16} />
              <span>{brush.label}</span>
              <kbd>{brush.shortcut}</kbd>
            </button>
          )
        })}
      </div>
      <label className="sculpt-slider" title={TOOLTIPS.size}>
        <span>Brush size</span>
        <input
          type="range"
          aria-label="Brush size"
          min={SIZE_MIN}
          max={SIZE_MAX}
          step={0.1}
          value={settings.size}
          onChange={(event) => update('size', clampSize(Number(event.target.value)))}
        />
        <output>{settings.size.toFixed(1)}%</output>
      </label>
      <label className="sculpt-slider" title={TOOLTIPS.strength}>
        <span>Strength</span>
        <input
          type="range"
          aria-label="Strength"
          min={0}
          max={100}
          step={1}
          value={settings.strength}
          onChange={(event) => update('strength', clampStrength(Number(event.target.value)))}
        />
        <output>{settings.strength}%</output>
      </label>
      <div className="sculpt-selects">
        <label title={TOOLTIPS.falloff}>
          <span>Falloff</span>
          <select
            className="compact-select"
            aria-label="Falloff"
            value={settings.falloff}
            onChange={(event) => update('falloff', event.target.value as Falloff)}
          >
            <option value="smooth">Smooth</option>
            <option value="linear">Linear</option>
            <option value="sharp">Sharp</option>
          </select>
        </label>
        <label title={TOOLTIPS.centre}>
          <span>Centre</span>
          <select
            className="compact-select"
            aria-label="Radial centre"
            value={settings.centre}
            onChange={(event) => update('centre', event.target.value as CentreMode)}
          >
            <option value="bounds">Bounds</option>
            <option value="origin">Origin</option>
          </select>
        </label>
      </div>
      <div className="sculpt-actions">
        <button className="icon-button" title={TOOLTIPS.undo} aria-label="Undo" disabled={!history.canUndo} onClick={onUndo}>
          <Undo2 size={15} />
        </button>
        <button className="icon-button" title={TOOLTIPS.redo} aria-label="Redo" disabled={!history.canRedo} onClick={onRedo}>
          <Redo2 size={15} />
        </button>
        <button className="icon-button" title={TOOLTIPS.reset} aria-label="Reset" disabled={!modified} onClick={onReset}>
          <RotateCcw size={15} />
        </button>
        <button
          className="button button-secondary button-small"
          title={TOOLTIPS.save}
          disabled={!modified || saving}
          onClick={onSave}
        >
          {saving ? <LoaderCircle className="spin" size={14} /> : <Save size={14} />} Save
        </button>
      </div>
    </div>
  )
}
