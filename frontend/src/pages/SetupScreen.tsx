import {
  Box,
  Check,
  ChevronDown,
  CircleAlert,
  Cpu,
  Download,
  ExternalLink,
  HardDrive,
  LoaderCircle,
} from 'lucide-react'
import type { SetupProgress, SetupStatus } from '../api'

export function SetupScreen({
  setup,
  progress,
  onInstall,
  onDownload,
  error,
}: {
  setup: SetupStatus
  progress: SetupProgress
  onInstall: () => void
  onDownload: () => void
  error: string | null
}) {
  const runtimeReady = setup.runtime.engine_available && setup.runtime.mlx_available
  const taskRunning = progress.status === 'running'
  return (
    <main className="setup-shell">
      <header className="setup-topbar">
        <div className="brand-lockup">
          <div className="brand-mark">
            <Box size={20} />
          </div>
          <div>
            <span className="brand-name">Sculptor</span>
            <span className="brand-caption">LOCAL 3D STUDIO</span>
          </div>
        </div>
        <span className="local-indicator">
          <i /> PRIVATE · ON DEVICE
        </span>
      </header>
      <div className="setup-body">
        <section className="setup-intro">
          <p className="eyebrow">FIRST-RUN SETUP</p>
          <h1>
            Prepare your
            <br />
            <em>local studio.</em>
          </h1>
          <p>
            Pixal3D runs on your Apple Silicon GPU. The app manages the local runtime and weights; inference
            and generated files stay on this Mac.
          </p>
          <div className="setup-hardware">
            <div>
              <Cpu size={16} />
              <span>
                {setup.system.architecture} · macOS {setup.system.macos ?? 'unknown'}
              </span>
            </div>
            <div>
              <HardDrive size={16} />
              <span>{(setup.storage.free_bytes / 1e9).toFixed(0)} GB available · about 27 GB required</span>
            </div>
          </div>
        </section>
        <section className="setup-checklist">
          <div className="setup-checklist-heading">
            <span>COMPONENT</span>
            <span>STATUS</span>
          </div>
          <SetupCheck
            label="Apple Silicon"
            detail={`${setup.system.architecture} · ${setup.system.macos ?? 'macOS'}`}
            ok={setup.system.apple_silicon}
          />
          <SetupCheck
            label="Python 3.12 inference environment"
            detail={
              setup.runtime.python_available ? setup.runtime.python : 'Created when runtime is installed'
            }
            ok={setup.runtime.python_available}
          />
          <SetupCheck
            label="Pixal3D-MLX & MLX / Metal"
            detail={setup.runtime.mlx_device ?? (runtimeReady ? 'Native GPU ready' : 'Not installed')}
            ok={runtimeReady}
          />
          <SetupCheck
            label="Pixal3D model weights"
            detail={
              setup.models.pixal3d_available
                ? 'Pinned checkpoint set found'
                : `${setup.models.pixal3d_missing.length} required files missing`
            }
            ok={setup.models.pixal3d_available}
          />
          <SetupCheck
            label="DINOv3 image encoder"
            detail={
              setup.models.dinov3_available
                ? 'Cached locally'
                : setup.hugging_face.authenticated
                  ? 'Authenticated; model approval or download required'
                  : 'Gated · access and HF login required'
            }
            ok={setup.models.dinov3_available}
          />
          <SetupCheck
            label="NAF feature upsampler"
            detail={
              setup.models.naf_available
                ? 'Converted safetensors found'
                : 'One-time local conversion required'
            }
            ok={setup.models.naf_available}
          />
          <div className="gated-note">
            <div className="gated-note-icon">
              <CircleAlert size={17} />
            </div>
            <div>
              <b>DINOv3 requires approved access</b>
              <p>
                Request DINOv3 access on its model page; authentication alone does not grant gated access.
                Use <code>hf auth login</code> in a terminal. You do not need to paste a token here.
              </p>
              <a href={setup.hugging_face.dinov3_access_url} target="_blank" rel="noreferrer">
                Open DINOv3 model page <ExternalLink size={13} />
              </a>
            </div>
          </div>
          <div className="setup-actions">
            {!runtimeReady ? (
              <button className="button button-primary" disabled={taskRunning} onClick={onInstall}>
                {taskRunning ? <LoaderCircle className="spin" size={16} /> : <Download size={16} />}
                {taskRunning ? 'Installing local runtime' : 'Install local runtime'}
              </button>
            ) : (
              <button
                className="button button-primary"
                disabled={
                  taskRunning ||
                  setup.storage.free_bytes < setup.storage.download_required_bytes
                }
                onClick={onDownload}
              >
                {taskRunning ? <LoaderCircle className="spin" size={16} /> : <Download size={16} />}
                {taskRunning ? 'Preparing model files' : 'Download model weights'}
              </button>
            )}
            {runtimeReady && !setup.models.dinov3_available && (
              <span className="setup-action-hint">Pixal3D and NAF can download now; DINOv3 needs approval and authentication.</span>
            )}
            {runtimeReady && setup.storage.free_bytes < setup.storage.download_required_bytes && (
              <span className="setup-action-hint">Free at least 27 GB before downloading.</span>
            )}
          </div>
          {error && (
            <p className="inline-error" role="alert">
              {error}
            </p>
          )}
          {progress.logs.length > 0 && (
            <details className="setup-log" open={taskRunning}>
              <summary>
                {progress.message ?? 'Setup log'} <ChevronDown size={14} />
              </summary>
              <pre>{progress.logs.slice(-80).join('\n')}</pre>
            </details>
          )}
          <p className="setup-footnote">
            Model downloads use the Hugging Face cache and skip existing files. No inference requests leave
            your machine.
          </p>
        </section>
      </div>
    </main>
  )
}

export function SetupCheck({ label, detail, ok }: { label: string; detail: string; ok: boolean }) {
  return (
    <div className="setup-check">
      <span className={`check-symbol ${ok ? 'check-ok' : ''}`}>{ok ? <Check size={14} /> : <span />}</span>
      <div>
        <b>{label}</b>
        <small>{detail}</small>
      </div>
      <span className={ok ? 'check-status-ok' : 'check-status-pending'}>{ok ? 'READY' : 'NEEDED'}</span>
    </div>
  )
}
