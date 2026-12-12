import {
  Check,
  ChevronDown,
  CircleAlert,
  Cpu,
  HardDrive,
  SlidersHorizontal,
} from 'lucide-react'
import type { GenerationSettings, SetupStatus, ShapeResolution } from '../api'
import { NumberField } from '../NumberField'
import { formatBytes } from '../format'

export function SettingsPanel({
  settings,
  updateSetting,
  setup,
  showHardware = true,
}: {
  settings: GenerationSettings
  updateSetting: <Key extends keyof GenerationSettings>(key: Key, value: GenerationSettings[Key]) => void
  setup: SetupStatus
  /** The Studio shows the hardware status under the queue instead, so it passes false. */
  showHardware?: boolean
}) {
  return (
    <aside className="settings-panel">
      <div className="panel-heading">
        <div>
          <SlidersHorizontal size={16} />
          <b>Parameters</b>
        </div>
        <span>{settings.resolution === 512 ? '512 SAFE MODE' : settings.resolution > 1024 ? `${settings.resolution} PX EXPERIMENTAL` : `${settings.resolution} PX DEFAULT`}</span>
      </div>
      <label className="field-label" htmlFor="resolution">
        Shape resolution{' '}
        <span title="1024 gives finer shape detail and peaks around 13 to 17 GB. 512 is faster and uses less memory. 1536 and 2048 are experimental: the model was trained up to 1024, and they need much more memory and time.">
          ⓘ
        </span>
      </label>
      <select
        id="resolution"
        value={settings.resolution}
        onChange={(event) => updateSetting('resolution', Number(event.target.value) as ShapeResolution)}
      >
        <option value={512}>512 · faster, less memory</option>
        <option value={1024}>
          1024 · default (more memory)
        </option>
        <option value={1536}>1536 · experimental</option>
        <option value={2048}>2048 · experimental, very heavy</option>
      </select>
      {settings.resolution === 1024 && (
        <div className="input-tip">
          <CircleAlert size={15} />
          <p>
            1024 peaks around 13 to 17 GB of unified memory ({formatBytes(setup.system.memory_total_bytes)} on this Mac).
            If it runs out of memory, retry at 512.
          </p>
        </div>
      )}
      {settings.resolution > 1024 && (
        <div className="input-tip">
          <CircleAlert size={15} />
          <p>
            Experimental. The model was trained up to 1024, so {settings.resolution} may or may not add real detail.
            It makes about {settings.resolution === 2048 ? 4 : 2}× the shape tokens of 1024 and may run out of
            memory ({formatBytes(setup.system.memory_total_bytes)} on this Mac) or take much longer. To keep the
            extra detail, set the watertight grid to Off or 1024 in Advanced options.
          </p>
        </div>
      )}
      <label className="field-label" htmlFor="texture-size">
        Texture size
      </label>
      <select
        id="texture-size"
        value={settings.texture_size}
        onChange={(event) => updateSetting('texture_size', Number(event.target.value) as 1024 | 2048 | 4096)}
      >
        <option value={1024}>1024 px · memory friendly</option>
        <option value={2048}>2048 px · detailed</option>
        <option value={4096}>4096 px · large output</option>
      </select>
      <div className="field-row-label">
        <label className="field-label" htmlFor="target-faces">
          Target mesh faces
        </label>
        <span>{settings.target_faces.toLocaleString()}</span>
      </div>
      <input
        id="target-faces"
        type="range"
        min="50000"
        max="500000"
        step="25000"
        value={settings.target_faces}
        onChange={(event) => updateSetting('target_faces', Number(event.target.value))}
      />
      <div className="range-ends">
        <span>50k</span>
        <span>500k</span>
      </div>
      <label className="field-label" htmlFor="quantization">
        Flow quantization
      </label>
      <select
        id="quantization"
        value={settings.quantize}
        onChange={(event) => updateSetting('quantize', Number(event.target.value) as 0 | 4 | 8)}
      >
        <option value={0}>FP16 · original precision</option>
        <option value={4}>INT4 · lower memory</option>
        <option value={8}>INT8 · balanced</option>
      </select>
      <div className="settings-divider" />
      <button
        className="advanced-toggle"
        onClick={(event) => {
          const panel = event.currentTarget.nextElementSibling
          panel?.classList.toggle('is-open')
          event.currentTarget.setAttribute(
            'aria-expanded',
            panel?.classList.contains('is-open') ? 'true' : 'false',
          )
        }}
        aria-expanded="false"
      >
        <span>Advanced options</span>
        <ChevronDown size={15} />
      </button>
      <div className="advanced-options">
        <label className="field-label" htmlFor="seed">
          Seed
        </label>
        <NumberField id="seed" value={settings.seed} min={0} max={2147483647} integer onCommit={(value) => updateSetting('seed', value)} />
        <label className="field-label" htmlFor="solid-grid">
          Watertight grid{' '}
          <span title="The surface is rebuilt on this voxel grid before simplification. Finer grids keep more detail but take longer and use more memory. Off keeps the raw surface, which is usually not watertight.">
            ⓘ
          </span>
        </label>
        <select
          id="solid-grid"
          value={settings.solid_grid}
          onChange={(event) => updateSetting('solid_grid', Number(event.target.value) as -1 | 0 | 512 | 768 | 1024)}
        >
          <option value={0}>Auto · match resolution, max 768</option>
          <option value={512}>512 · faster</option>
          <option value={768}>768 · finer detail</option>
          <option value={1024}>1024 · finest, slowest, most memory</option>
          <option value={-1}>Off · raw surface, not watertight</option>
        </select>
        <label className="field-label" htmlFor="smoothing-passes">
          Smoothing passes{' '}
          <span title="Taubin passes applied to the rebuilt surface. More removes stair-steps and noise but softens fine detail such as hair and facial features. 0 disables smoothing.">
            ⓘ
          </span>
        </label>
        <NumberField id="smoothing-passes" value={settings.smoothing_passes} min={0} max={40} integer onCommit={(value) => updateSetting('smoothing_passes', value)} />
        <label className="field-label" htmlFor="shape-steps">
          Shape steps{' '}
          <span title="Denoising steps used to build the 3D shape. More steps give finer, more settled geometry but take longer. Past about 20 the gain is usually small.">
            ⓘ
          </span>
        </label>
        <NumberField id="shape-steps" value={settings.shape_steps} min={4} max={40} integer onCommit={(value) => updateSetting('shape_steps', value)} />
        <label className="field-label" htmlFor="shape-guidance">
          Shape guidance{' '}
          <span title="How strongly the shape is pulled toward your input image. Higher keeps closer to the photo's silhouette and features, such as a face, but can add bumps or noise. Lower gives a smoother, more generic form.">
            ⓘ
          </span>
        </label>
        <NumberField id="shape-guidance" value={settings.shape_guidance} min={0} max={20} step={0.5} onCommit={(value) => updateSetting('shape_guidance', value)} />
        <label className="field-label" htmlFor="texture-steps">
          Texture steps{' '}
          <span title="Denoising steps used to paint the colour onto the model. More steps give cleaner, more even colour but take longer. Texture has no effect on the printed shape.">
            ⓘ
          </span>
        </label>
        <NumberField id="texture-steps" value={settings.texture_steps} min={4} max={40} integer onCommit={(value) => updateSetting('texture_steps', value)} />
        <label className="field-label" htmlFor="texture-guidance">
          Texture guidance{' '}
          <span title="How strongly the colour follows your input image. 1 is no extra guidance. Higher copies the photo's colours more closely but can oversaturate. Texture does not change the shape.">
            ⓘ
          </span>
        </label>
        <NumberField id="texture-guidance" value={settings.texture_guidance} min={0} max={10} step={0.5} onCommit={(value) => updateSetting('texture_guidance', value)} />
        <Toggle
          label="Remove background"
          checked={settings.remove_background}
          onChange={(checked) => updateSetting('remove_background', checked)}
        />
        <Toggle
          label="Estimate camera automatically"
          checked={settings.estimate_camera}
          onChange={(checked) => updateSetting('estimate_camera', checked)}
        />
        <Toggle
          label="Keep largest component"
          checked={settings.keep_largest}
          onChange={(checked) => updateSetting('keep_largest', checked)}
        />
        <Toggle
          label="Save resumable checkpoints"
          checked={settings.save_checkpoints}
          onChange={(checked) => updateSetting('save_checkpoints', checked)}
        />
      </div>
      {showHardware && <HardwareStatus setup={setup} />}
    </aside>
  )
}

/** The Mac's chip, free storage and memory, shown under the settings or the queue. */
export function HardwareStatus({ setup }: { setup: SetupStatus }) {
  return (
    <div className="hardware-status">
      <div className="settings-divider" />
      <div className="hardware-mini">
        <div className="hardware-icon">
          <Cpu size={16} />
        </div>
        <div>
          <b>Apple Silicon · MLX</b>
          <span>{setup.runtime.mlx_device ?? 'Metal GPU ready'}</span>
        </div>
        <span className="hardware-ok">
          <Check size={13} />
        </span>
      </div>
      <div className="hardware-storage">
        <HardDrive size={14} />
        <span>{(setup.storage.free_bytes / 1e9).toFixed(0)} GB storage free</span>
      </div>
      <p className="memory-note">
        {formatBytes(setup.system.memory_total_bytes)} unified memory ·{' '}
        {formatBytes(setup.system.memory_available_bytes)} available now. 1024 peaks around 13 to 17 GB;
        512 is the lighter option.
      </p>
    </div>
  )
}


export function Toggle({
  label,
  checked,
  onChange,
}: {
  label: string
  checked: boolean
  onChange: (checked: boolean) => void
}) {
  return (
    <label className="toggle-row">
      <span>{label}</span>
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <i />
    </label>
  )
}
