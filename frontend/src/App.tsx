import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode, RefObject } from 'react'
import {
  Box,
  Check,
  Crop,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  Cpu,
  Download,
  ExternalLink,
  FileArchive,
  FolderClock,
  HardDrive,
  ImagePlus,
  LoaderCircle,
  Menu,
  Moon,
  Move3d,
  RotateCcw,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  X,
  Zap,
} from 'lucide-react'
import { api } from './api'
import type { GenerationJob, GenerationSettings, MeshDiagnostics, SetupProgress, SetupStatus } from './api'
import { ImageCropper } from './ImageCropper'
import type { CameraView, ModelStats, StudioLight } from './ModelViewer'

const ModelViewer = lazy(() => import('./ModelViewer').then((module) => ({ default: module.ModelViewer })))

type Page = 'studio' | 'history' | 'status' | 'settings'

const defaultSettings: GenerationSettings = {
  resolution: 1024,
  texture_size: 1024,
  target_faces: 500_000,
  quantize: 0,
  seed: 42,
  remove_background: true,
  estimate_camera: true,
  keep_largest: false,
  save_checkpoints: true,
  smoothing_passes: 6,
  solid_grid: 768,
  shape_steps: 12,
  shape_guidance: 7.5,
  texture_steps: 12,
  texture_guidance: 1.0,
}

function formatBytes(bytes: number) {
  if (bytes < 1_000_000) return `${(bytes / 1_000).toFixed(0)} KB`
  if (bytes < 1_000_000_000) return `${(bytes / 1_000_000).toFixed(1)} MB`
  return `${(bytes / 1_000_000_000).toFixed(1)} GB`
}

function formatDuration(seconds: number | null | undefined) {
  if (seconds == null) return '—'
  const minutes = Math.floor(seconds / 60)
  const remainder = Math.floor(seconds % 60)
  return minutes ? `${minutes}m ${remainder.toString().padStart(2, '0')}s` : `${remainder}s`
}

function dateLabel(value: string) {
  return new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  }).format(new Date(value))
}

function errorText(error: unknown) {
  return error instanceof Error ? error.message : 'Something went wrong.'
}

type Theme = 'dark' | 'light'

// Light (Paper) is the default. The key is new so browsers that saved an earlier
// system-based choice also start in Paper; the toggle still switches to dark.
const THEME_KEY = 'sculptor-theme'

function initialTheme(): Theme {
  return localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light'
}

function App() {
  const [theme, setTheme] = useState<Theme>(initialTheme)
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem(THEME_KEY, theme)
  }, [theme])

  const [setup, setSetup] = useState<SetupStatus | null>(null)
  const [setupProgress, setSetupProgress] = useState<SetupProgress>({ status: 'idle', logs: [] })
  const [serverError, setServerError] = useState<string | null>(null)
  const [jobs, setJobs] = useState<GenerationJob[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(() => localStorage.getItem('pixal3d-selected'))
  const [page, setPage] = useState<Page>('studio')
  const [settings, setSettings] = useState<GenerationSettings>(defaultSettings)
  const [file, setFile] = useState<File | null>(null)
  const [originalFile, setOriginalFile] = useState<File | null>(null)
  const [isCropping, setIsCropping] = useState(false)
  const [imageUrl, setImageUrl] = useState<string | null>(null)
  const [imageMetadata, setImageMetadata] = useState<{ width: number; height: number } | null>(null)
  const [imageError, setImageError] = useState<string | null>(null)
  const [isValidating, setIsValidating] = useState(false)
  const [isDragging, setIsDragging] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [wireframe, setWireframe] = useState(false)
  const [cameraView, setCameraView] = useState<CameraView>('front')
  const [light, setLight] = useState<StudioLight>('balanced')
  const [background, setBackground] = useState('#202526')
  const [modelStats, setModelStats] = useState<{ jobId: string; stats: ModelStats } | null>(null)
  const [diagnostics, setDiagnostics] = useState<{ jobId: string; value: MeshDiagnostics } | null>(null)
  const [isConverting, setIsConverting] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  const selectedJob = useMemo(() => jobs.find((job) => job.id === selectedId) ?? null, [jobs, selectedId])
  const activeJob = jobs.find((job) => job.status === 'running') ?? null
  const visibleModelStats = modelStats && modelStats.jobId === selectedJob?.id ? modelStats.stats : null
  const visibleDiagnostics = diagnostics && diagnostics.jobId === selectedJob?.id ? diagnostics.value : null
  const setupReady = setup?.ready
  const jobPollInterval = activeJob ? 1200 : 5000
  const onViewerStats = useCallback(
    (stats: ModelStats) => {
      if (selectedId) setModelStats({ jobId: selectedId, stats })
    },
    [selectedId],
  )

  useEffect(() => {
    let mounted = true
    Promise.all([api.status(), api.jobs(), api.setupProgress()])
      .then(([nextSetup, nextJobs, progress]) => {
        if (!mounted) return
        setSetup(nextSetup)
        setJobs(nextJobs)
        setSetupProgress(progress)
        setServerError(null)
        const saved = localStorage.getItem('pixal3d-selected')
        const active = nextJobs.find((job) => job.status === 'running')
        const chosen = active?.id ?? nextJobs.find((job) => job.id === saved)?.id ?? nextJobs[0]?.id
        if (chosen) setSelectedId(chosen)
      })
      .catch((error: unknown) => mounted && setServerError(errorText(error)))
    return () => {
      mounted = false
    }
  }, [])

  useEffect(() => {
    if (selectedId) localStorage.setItem('pixal3d-selected', selectedId)
    else localStorage.removeItem('pixal3d-selected')
  }, [selectedId])

  useEffect(() => {
    if (!imageUrl) return
    return () => URL.revokeObjectURL(imageUrl)
  }, [imageUrl])

  useEffect(() => {
    if (setupReady !== false) return
    const timer = window.setInterval(() => {
      Promise.all([api.status(), api.setupProgress()])
        .then(([nextSetup, progress]) => {
          setSetup(nextSetup)
          setSetupProgress(progress)
        })
        .catch(() => undefined)
    }, 3500)
    return () => window.clearInterval(timer)
  }, [setupReady])

  useEffect(() => {
    const timer = window.setInterval(
      () =>
        api
          .jobs()
          .then(setJobs)
          .catch(() => undefined),
      jobPollInterval,
    )
    return () => window.clearInterval(timer)
  }, [jobPollInterval])

  async function loadFile(nextFile: File | undefined) {
    if (!nextFile) return
    // A new upload starts a new generation, so the viewport stops showing a past render.
    setSelectedId(null)
    setOriginalFile(nextFile)
    await acceptFile(nextFile)
  }

  function clearUpload() {
    setFile(null)
    setOriginalFile(null)
    setImageUrl(null)
    setImageMetadata(null)
    setImageError(null)
    setIsCropping(false)
  }

  function startNewGeneration() {
    setPage('studio')
    setSelectedId(null)
    clearUpload()
  }

  function openJob(jobId: string) {
    setSelectedId(jobId)
    setPage('studio')
    clearUpload()
  }

  async function reuseSource(job: GenerationJob) {
    try {
      const response = await fetch(`/api/jobs/${job.id}/original`, { cache: 'no-cache' })
      if (!response.ok) throw new Error('Could not load the source image.')
      const blob = await response.blob()
      await loadFile(new File([blob], job.original_name, { type: blob.type || 'image/png' }))
    } catch (error) {
      setActionError(errorText(error))
    }
  }

  async function acceptFile(nextFile: File) {
    setImageUrl(URL.createObjectURL(nextFile))
    setFile(nextFile)
    setImageMetadata(null)
    setImageError(null)
    setActionError(null)
    setIsValidating(true)
    try {
      const metadata = await api.validateImage(nextFile)
      setImageMetadata({ width: metadata.width, height: metadata.height })
    } catch (error) {
      setImageError(errorText(error))
    } finally {
      setIsValidating(false)
    }
  }

  async function generate() {
    if (!file || !imageMetadata || activeJob) return
    setActionError(null)
    try {
      const job = await api.generate(file, settings)
      setJobs((current) => [job, ...current.filter((item) => item.id !== job.id)])
      setSelectedId(job.id)
      setPage('studio')
      clearUpload()
    } catch (error) {
      setActionError(errorText(error))
    }
  }

  async function cancelGeneration() {
    if (!activeJob) return
    try {
      const job = await api.cancel(activeJob.id)
      setJobs((current) => current.map((item) => (item.id === job.id ? job : item)))
    } catch (error) {
      setActionError(errorText(error))
    }
  }

  async function resumeGeneration(job: GenerationJob) {
    try {
      const next = await api.resume(job.id)
      setJobs((current) => current.map((item) => (item.id === next.id ? next : item)))
    } catch (error) {
      setActionError(errorText(error))
    }
  }

  async function deleteGeneration(job: GenerationJob) {
    if (!window.confirm(`Delete “${job.original_name}” and its local files?`)) return
    try {
      await api.remove(job.id)
      setJobs((current) => current.filter((item) => item.id !== job.id))
      if (selectedId === job.id) setSelectedId(null)
    } catch (error) {
      setActionError(errorText(error))
    }
  }

  async function convertStl() {
    if (!selectedJob) return
    setIsConverting(true)
    setActionError(null)
    try {
      const result = await api.convertStl(selectedJob.id)
      setDiagnostics({ jobId: selectedJob.id, value: result.diagnostics })
    } catch (error) {
      setActionError(errorText(error))
    } finally {
      setIsConverting(false)
    }
  }

  function updateSetting<Key extends keyof GenerationSettings>(key: Key, value: GenerationSettings[Key]) {
    setSettings((current) => ({ ...current, [key]: value }))
  }

  if (serverError && !setup)
    return (
      <div className="startup-error">
        <div className="brand-mark">
          <Box size={20} />
        </div>
        <p className="eyebrow">PIXAL / LOCAL STUDIO</p>
        <h1>Studio server unavailable</h1>
        <p>{serverError}</p>
        <button className="button button-primary" onClick={() => window.location.reload()}>
          <RotateCcw size={16} /> Retry connection
        </button>
      </div>
    )
  if (!setup)
    return (
      <div className="boot-screen">
        <span className="spinner" />
        Preparing your studio
      </div>
    )
  if (!setup.ready)
    return (
      <SetupScreen
        setup={setup}
        progress={setupProgress}
        onInstall={() =>
          api
            .installRuntime()
            .then(setSetupProgress)
            .catch((error) => setActionError(errorText(error)))
        }
        onDownload={() =>
          api
            .downloadModels()
            .then(setSetupProgress)
            .catch((error) => setActionError(errorText(error)))
        }
        error={actionError}
      />
    )

  return (
    <div className="studio-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark">
            <Box size={20} strokeWidth={2.2} />
          </div>
          <div className="nav-text">
            <span className="brand-name">Sculptor</span>
            <span className="brand-caption">LOCAL 3D STUDIO</span>
          </div>
        </div>
        <button className="new-project-button" onClick={startNewGeneration}>
          <ImagePlus size={16} /> <span className="nav-text">New generation</span> <span className="nav-text">⌘ N</span>
        </button>
        <p className="nav-label nav-text">WORKSPACE</p>
        <nav className="primary-nav" aria-label="Main navigation">
          <NavButton
            active={page === 'studio'}
            icon={<Move3d size={17} />}
            label="Studio"
            onClick={() => setPage('studio')}
          />
          <NavButton
            active={page === 'history'}
            icon={<FolderClock size={17} />}
            label="Generations"
            count={jobs.length}
            onClick={() => setPage('history')}
          />
          <NavButton
            active={page === 'status'}
            icon={<Cpu size={17} />}
            label="Model status"
            onClick={() => setPage('status')}
          />
          <NavButton
            active={page === 'settings'}
            icon={<Settings2 size={17} />}
            label="Settings"
            onClick={() => setPage('settings')}
          />
        </nav>
        <div className="sidebar-history">
          <div className="sidebar-history-heading">
            <span>RECENT</span>
            <button aria-label="View all generations" onClick={() => setPage('history')}>
              <ChevronRight size={14} />
            </button>
          </div>
          {jobs.slice(0, 4).map((job) => (
            <button
              key={job.id}
              className={`recent-job ${selectedId === job.id ? 'is-selected' : ''}`}
              onClick={() => openJob(job.id)}
            >
              <span className={`job-dot job-dot-${job.status}`} />
              <span className="recent-job-copy">
                <b>{job.original_name}</b>
                <small>{dateLabel(job.created_at)}</small>
              </span>
            </button>
          ))}
          {!jobs.length && <p className="sidebar-empty">Your models will appear here.</p>}
        </div>
        <div className="sidebar-footer">
          <span className="local-indicator">
            <i /> Running on this Mac
          </span>
          <span className="sidebar-build">PIXAL3D-MLX</span>
        </div>
      </aside>

      <div className="studio-content">
        <header className="topbar">
          <div className="mobile-brand">
            <div className="brand-mark">
              <Box size={18} />
            </div>
            <b>Sculptor</b>
          </div>
          <div className="breadcrumb">
            <span>Workspace</span>
            <ChevronRight size={14} />
            <b>{pageLabel(page)}</b>
          </div>
          <div className="topbar-right">
            {activeJob ? (
              <span className="topbar-job">
                <i /> Generation running
              </span>
            ) : (
              <span className="topbar-state">
                <CircleCheck size={14} /> Model ready
              </span>
            )}
            <span className="device-chip">
              <span className="device-led" /> Apple Silicon
            </span>
            <button
              className="icon-button theme-toggle"
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              onClick={() => setTheme((current) => (current === 'dark' ? 'light' : 'dark'))}
            >
              {theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            <button
              className="icon-button mobile-menu"
              aria-label="Open generations"
              onClick={() => setPage('history')}
            >
              <Menu size={18} />
            </button>
          </div>
        </header>

        {page === 'studio' && (
          <main className="workbench">
            <div className="input-rail">
              <UploadPanel
                sourceJob={selectedJob}
                onReuse={() => selectedJob && reuseSource(selectedJob)}
                file={file}
                imageUrl={imageUrl}
                imageMetadata={imageMetadata}
                isValidating={isValidating}
                imageError={imageError}
                isDragging={isDragging}
                fileInput={fileInput}
                onFile={loadFile}
                onDrag={setIsDragging}
                onClear={() => {
                  setFile(null)
                  setOriginalFile(null)
                  setImageMetadata(null)
                  setImageError(null)
                }}
                onCrop={() => setIsCropping(true)}
                onResetCrop={() => originalFile && acceptFile(originalFile)}
                isCropped={Boolean(file && originalFile && file !== originalFile)}
              />
              <div className="input-tip">
                <CircleAlert size={15} />
                <p>
                  Best results come from one clear subject. Busy backgrounds or multiple views may merge into
                  a single shape.
                </p>
              </div>
              <button
                className="button button-generate"
                disabled={!file || !imageMetadata || isValidating || Boolean(activeJob)}
                onClick={generate}
              >
                {activeJob ? <LoaderCircle className="spin" size={17} /> : <Sparkles size={17} />}
                {activeJob ? 'Generation in progress' : 'Generate model'}
                {!activeJob && <span>↗</span>}
              </button>
              {actionError && (
                <p className="inline-error" role="alert">
                  {actionError}
                </p>
              )}
              <div className="generation-summary">
                <div>
                  <span>RESOLUTION</span>
                  <b>{settings.resolution} px</b>
                </div>
                <div>
                  <span>OUTPUT</span>
                  <b>{settings.target_faces.toLocaleString()} faces</b>
                </div>
              </div>
            </div>

            <section className="model-stage" aria-label="Generated model viewer">
              <div className="stage-toolbar">
                <div className="stage-title">
                  <span className="stage-kicker">VIEWPORT</span>
                  <b>{selectedJob?.original_name ?? 'Untitled object'}</b>
                </div>
                {selectedJob?.has_model && (
                  <div className="viewer-tools">
                    <div className="view-toggle" aria-label="Camera view">
                      {(['front', 'side', 'rear'] as const).map((view) => (
                        <button
                          key={view}
                          className={cameraView === view ? 'selected' : ''}
                          onClick={() => setCameraView(view)}
                        >
                          {view}
                        </button>
                      ))}
                    </div>
                    <button
                      className={`icon-button ${wireframe ? 'active' : ''}`}
                      title="Toggle wireframe"
                      aria-label="Toggle wireframe"
                      onClick={() => setWireframe((value) => !value)}
                    >
                      <Box size={16} />
                    </button>
                    <select
                      className="compact-select"
                      aria-label="Studio lighting"
                      value={light}
                      onChange={(event) => setLight(event.target.value as StudioLight)}
                    >
                      <option value="balanced">Balanced light</option>
                      <option value="warm">Warm light</option>
                      <option value="cool">Cool light</option>
                    </select>
                    <select
                      className="compact-select background-select"
                      aria-label="Viewer background"
                      value={background}
                      onChange={(event) => setBackground(event.target.value)}
                    >
                      <option value="#202526">Graphite</option>
                      <option value="#15191b">Black</option>
                      <option value="#e4e6e1">Mist</option>
                    </select>
                  </div>
                )}
              </div>
              <div className="viewport">
                {selectedJob?.has_model ? (
                  <Suspense
                    fallback={
                      <div className="viewport-empty">
                        <span className="spinner" /> Loading 3D viewer
                      </div>
                    }
                  >
                    <ModelViewer
                      key={selectedJob.id}
                      url={`/api/jobs/${selectedJob.id}/download`}
                      wireframe={wireframe}
                      background={background}
                      light={light}
                      view={cameraView}
                      onStats={onViewerStats}
                    />
                  </Suspense>
                ) : activeJob ? (
                  <GenerationProgress job={activeJob} onCancel={cancelGeneration} />
                ) : (
                  <div className="viewport-empty">
                    <div className="empty-object">
                      <div className="empty-object-shape">
                        <Box size={44} strokeWidth={1.1} />
                      </div>
                      <span className="empty-axis axis-x" />
                      <span className="empty-axis axis-y" />
                      <span className="empty-axis axis-z" />
                    </div>
                    <span className="empty-overline">MODEL VIEWPORT</span>
                    <b>{selectedJob ? 'This generation has no model' : 'Your object will take shape here'}</b>
                    <span>Upload an image to begin</span>
                  </div>
                )}
              </div>
              {selectedJob?.has_model && (
                <div className="model-footer">
                  <div className="model-metrics">
                    <span>
                      <b>{(visibleModelStats?.triangles ?? 0).toLocaleString()}</b> triangles
                    </span>
                    {visibleModelStats && (
                      <span>
                        <b>{visibleModelStats.dimensions.map((value) => value.toFixed(2)).join(' × ')}</b>{' '}
                        dimensions
                      </span>
                    )}
                    <span>{formatDuration(selectedJob.duration_seconds)} render</span>
                  </div>
                  <div className="export-actions">
                    <a
                      className="icon-button"
                      href={`/api/jobs/${selectedJob.id}/download`}
                      download
                      title="Download GLB"
                      aria-label="Download GLB"
                    >
                      <Download size={16} />
                    </a>
                    <a
                      className="icon-button"
                      href={`/api/jobs/${selectedJob.id}/archive`}
                      download
                      title="Download generation files"
                      aria-label="Download generation files"
                    >
                      <FileArchive size={16} />
                    </a>
                    <button
                      className="button button-secondary button-small"
                      disabled={isConverting}
                      onClick={convertStl}
                    >
                      {isConverting ? <LoaderCircle className="spin" size={14} /> : <Download size={14} />}{' '}
                      Export STL
                    </button>
                  </div>
                </div>
              )}
              {visibleDiagnostics && selectedJob && (
                <DiagnosticsPanel diagnostics={visibleDiagnostics} jobId={selectedJob.id} />
              )}
            </section>
            <SettingsPanel settings={settings} updateSetting={updateSetting} setup={setup} />
          </main>
        )}

        {page === 'history' && (
          <HistoryPage
            jobs={jobs}
            selectedId={selectedId}
            onOpen={(job) => openJob(job.id)}
            onDelete={deleteGeneration}
            onResume={resumeGeneration}
          />
        )}
        {page === 'status' && <StatusPage setup={setup} jobs={jobs} />}
        {isCropping && imageUrl && file && (
          <ImageCropper
            src={imageUrl}
            fileName={file.name}
            onCancel={() => setIsCropping(false)}
            onApply={(cropped) => {
              setIsCropping(false)
              void acceptFile(cropped)
            }}
          />
        )}
        {page === 'settings' && (
          <SettingsPage settings={settings} updateSetting={updateSetting} setup={setup} />
        )}
      </div>
    </div>
  )
}

function pageLabel(page: Page) {
  return { studio: 'Studio', history: 'Generations', status: 'Model status', settings: 'Settings' }[page]
}

function NavButton({
  active,
  icon,
  label,
  count,
  onClick,
}: {
  active: boolean
  icon: ReactNode
  label: string
  count?: number
  onClick: () => void
}) {
  return (
    <button className={`nav-button ${active ? 'active' : ''}`} onClick={onClick} title={label}>
      {icon}
      <span className="nav-text">{label}</span>
      {count !== undefined && count > 0 && <small className="nav-text">{count}</small>}
    </button>
  )
}

function UploadPanel({
  sourceJob,
  onReuse,
  file,
  imageUrl,
  imageMetadata,
  isValidating,
  imageError,
  isDragging,
  fileInput,
  onFile,
  onDrag,
  onClear,
  onCrop,
  onResetCrop,
  isCropped,
}: {
  file: File | null
  imageUrl: string | null
  imageMetadata: { width: number; height: number } | null
  isValidating: boolean
  imageError: string | null
  isDragging: boolean
  fileInput: RefObject<HTMLInputElement | null>
  onFile: (file: File | undefined) => void
  onDrag: (dragging: boolean) => void
  onClear: () => void
  onCrop: () => void
  onResetCrop: () => void
  isCropped: boolean
  sourceJob: GenerationJob | null
  onReuse: () => void
}) {
  if (sourceJob) {
    // Viewing a past render: show the image that produced it, read-only.
    return (
      <section className="upload-panel">
        <div className="uploaded-image">
          <img src={`/api/jobs/${sourceJob.id}/original`} alt="Source image for the selected generation" />
          <div className="uploaded-image-actions">
            <button title="Use as new source" aria-label="Use as new source" onClick={onReuse}>
              <Upload size={15} />
            </button>
          </div>
          <div className="image-caption">
            <span>{sourceJob.original_name}</span>
            <b>
              {sourceJob.image.width} × {sourceJob.image.height} · source of this render
            </b>
          </div>
        </div>
        <div className="upload-meta">
          <CircleCheck size={14} /> Showing the source for the selected generation
        </div>
      </section>
    )
  }
  return (
    <section
      className={`upload-panel ${isDragging ? 'dragging' : ''}`}
      onDragOver={(event) => {
        event.preventDefault()
        onDrag(true)
      }}
      onDragLeave={() => onDrag(false)}
      onDrop={(event) => {
        event.preventDefault()
        onDrag(false)
        onFile(event.dataTransfer.files[0])
      }}
    >
      <input
        ref={fileInput}
        className="visually-hidden"
        type="file"
        accept="image/png,image/jpeg,image/webp"
        onChange={(event) => onFile(event.target.files?.[0])}
      />
      {imageUrl ? (
        <div className="uploaded-image">
          <img src={imageUrl} alt="Selected image for 3D generation" />
          <div className="uploaded-image-actions">
            <button title="Crop image" aria-label="Crop image" onClick={onCrop}>
              <Crop size={15} />
            </button>
            {isCropped && (
              <button title="Reset to original" aria-label="Reset to original" onClick={onResetCrop}>
                <RotateCcw size={15} />
              </button>
            )}
            <button
              title="Replace image"
              aria-label="Replace image"
              onClick={() => fileInput.current?.click()}
            >
              <Upload size={15} />
            </button>
            <button title="Remove image" aria-label="Remove image" onClick={onClear}>
              <X size={15} />
            </button>
          </div>
          <div className="image-caption">
            <span>{file?.name}</span>
            <b>{imageMetadata ? `${imageMetadata.width} × ${imageMetadata.height}` : 'Checking image'}</b>
          </div>
        </div>
      ) : (
        <button className="upload-dropzone" onClick={() => fileInput.current?.click()}>
          <span className="upload-icon">
            <Upload size={19} />
          </span>
          <b>{isDragging ? 'Release to add image' : 'Drop your image here'}</b>
          <span>
            or <u>browse files</u>
          </span>
          <small>
            PNG · JPEG · WEBP <i /> UP TO 20 MB
          </small>
        </button>
      )}
      <div className="upload-meta">
        {isValidating ? (
          <>
            <span className="spinner small-spinner" /> Validating image
          </>
        ) : imageError ? (
          <span className="field-error">{imageError}</span>
        ) : file && imageMetadata ? (
          <>
            <CircleCheck size={14} /> {formatBytes(file.size)} · ready to generate
          </>
        ) : (
          <>
            <ImagePlus size={14} /> Add one source image
          </>
        )}
      </div>
    </section>
  )
}

function SettingsPanel({
  settings,
  updateSetting,
  setup,
}: {
  settings: GenerationSettings
  updateSetting: <Key extends keyof GenerationSettings>(key: Key, value: GenerationSettings[Key]) => void
  setup: SetupStatus
}) {
  return (
    <aside className="settings-panel">
      <div className="panel-heading">
        <div>
          <SlidersHorizontal size={16} />
          <b>Parameters</b>
        </div>
        <span>{settings.resolution === 512 ? '512 SAFE MODE' : `${settings.resolution} PX DEFAULT`}</span>
      </div>
      <label className="field-label" htmlFor="resolution">
        Shape resolution{' '}
        <span title="1024 gives finer shape detail and peaks around 13 to 17 GB. 512 is faster and uses less memory.">
          ⓘ
        </span>
      </label>
      <select
        id="resolution"
        value={settings.resolution}
        onChange={(event) => updateSetting('resolution', Number(event.target.value) as 512 | 1024)}
      >
        <option value={512}>512 · faster, less memory</option>
        <option value={1024}>
          1024 · default (more memory)
        </option>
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
        <input
          id="seed"
          type="number"
          min="0"
          max="2147483647"
          value={settings.seed}
          onChange={(event) => updateSetting('seed', Number(event.target.value))}
        />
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
        <input
          id="smoothing-passes"
          type="number"
          min="0"
          max="40"
          step="1"
          value={settings.smoothing_passes}
          onChange={(event) => {
            const value = Math.min(40, Math.max(0, Math.round(Number(event.target.value) || 0)))
            updateSetting('smoothing_passes', value)
          }}
        />
        <label className="field-label" htmlFor="shape-steps">
          Shape steps{' '}
          <span title="Denoising steps used to build the 3D shape. More steps give finer, more settled geometry but take longer. Past about 20 the gain is usually small.">
            ⓘ
          </span>
        </label>
        <input
          id="shape-steps"
          type="number"
          min="4"
          max="40"
          step="1"
          value={settings.shape_steps}
          onChange={(event) => {
            const value = Math.min(40, Math.max(4, Math.round(Number(event.target.value) || 4)))
            updateSetting('shape_steps', value)
          }}
        />
        <label className="field-label" htmlFor="shape-guidance">
          Shape guidance{' '}
          <span title="How strongly the shape is pulled toward your input image. Higher keeps closer to the photo's silhouette and features, such as a face, but can add bumps or noise. Lower gives a smoother, more generic form.">
            ⓘ
          </span>
        </label>
        <input
          id="shape-guidance"
          type="number"
          min="0"
          max="20"
          step="0.5"
          value={settings.shape_guidance}
          onChange={(event) => {
            const value = Math.min(20, Math.max(0, Number(event.target.value) || 0))
            updateSetting('shape_guidance', value)
          }}
        />
        <label className="field-label" htmlFor="texture-steps">
          Texture steps{' '}
          <span title="Denoising steps used to paint the colour onto the model. More steps give cleaner, more even colour but take longer. Texture has no effect on the printed shape.">
            ⓘ
          </span>
        </label>
        <input
          id="texture-steps"
          type="number"
          min="4"
          max="40"
          step="1"
          value={settings.texture_steps}
          onChange={(event) => {
            const value = Math.min(40, Math.max(4, Math.round(Number(event.target.value) || 4)))
            updateSetting('texture_steps', value)
          }}
        />
        <label className="field-label" htmlFor="texture-guidance">
          Texture guidance{' '}
          <span title="How strongly the colour follows your input image. 1 is no extra guidance. Higher copies the photo's colours more closely but can oversaturate. Texture does not change the shape.">
            ⓘ
          </span>
        </label>
        <input
          id="texture-guidance"
          type="number"
          min="0"
          max="10"
          step="0.5"
          value={settings.texture_guidance}
          onChange={(event) => {
            const value = Math.min(10, Math.max(0, Number(event.target.value) || 0))
            updateSetting('texture_guidance', value)
          }}
        />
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
    </aside>
  )
}

function Toggle({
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

function GenerationProgress({ job, onCancel }: { job: GenerationJob; onCancel: () => void }) {
  return (
    <div className="generation-progress">
      <div className="generation-orbit">
        <div className="orbit-ring orbit-ring-one" />
        <div className="orbit-ring orbit-ring-two" />
        <div className="orbit-core">
          <Box size={25} />
        </div>
      </div>
      <p className="eyebrow">LOCAL INFERENCE · MLX / METAL</p>
      <h2>{job.stage}</h2>
      <p className="progress-caption">Pixal3D is working through the image-to-mesh pipeline.</p>
      <div className="progress-facts">
        <div>
          <span>ELAPSED</span>
          <b>{formatDuration(job.duration_seconds)}</b>
        </div>
        <div>
          <span>PROCESS</span>
          <b>
            <i className="live-dot" /> Running
          </b>
        </div>
        <div>
          <span>MEMORY</span>
          <b>{job.memory_bytes ? formatBytes(job.memory_bytes) : 'Sampling'}</b>
        </div>
      </div>
      <div className="stage-track" aria-label={`Current stage: ${job.stage}`}>
        {['Structure', 'Shape', 'Geometry', 'Texture', 'Export'].map((stage, index) => (
          <span key={stage} className={stageIsReached(job.stage, index) ? 'reached' : ''}>
            {stage}
          </span>
        ))}
      </div>
      <details className="live-log">
        <summary>
          Live process log <ChevronDown size={14} />
        </summary>
        <pre>{job.logs.slice(-50).join('\n') || 'Waiting for first stage output…'}</pre>
      </details>
      <button className="button button-cancel" onClick={onCancel}>
        <X size={15} /> Cancel generation
      </button>
    </div>
  )
}

function stageIsReached(stage: string, index: number) {
  const points = ['sparse structure', 'shape', 'geometry', 'texture', 'export', 'finalizing']
  const match = points.findIndex((point) => stage.toLowerCase().includes(point))
  return index < Math.max(match, 0)
}

function DiagnosticsPanel({ diagnostics, jobId }: { diagnostics: MeshDiagnostics; jobId: string }) {
  return (
    <div className="diagnostics-panel">
      <div className="diagnostics-heading">
        <CircleAlert size={16} />
        <b>Mesh checks</b>
        <a href={`/api/jobs/${jobId}/stl/download`} download>
          Download STL <Download size={13} />
        </a>
      </div>
      <div className="diagnostics-grid">
        <span>
          Watertight<b>{diagnostics.watertight ? 'Yes' : 'No'}</b>
        </span>
        <span>
          Non-manifold edges<b>{diagnostics.non_manifold_edges}</b>
        </span>
        <span>
          Components<b>{diagnostics.components}</b>
        </span>
        <span>
          Triangles<b>{diagnostics.triangles.toLocaleString()}</b>
        </span>
        <span>
          Bounds<b>{diagnostics.bounds_dimensions.map((value) => value.toFixed(2)).join(' × ')}</b>
        </span>
      </div>
      <p>
        {diagnostics.warning}{' '}
        {diagnostics.watertight ? '' : 'The mesh is not watertight and may need repair before printing.'}
      </p>
    </div>
  )
}

function HistoryPage({
  jobs,
  selectedId,
  onOpen,
  onDelete,
  onResume,
}: {
  jobs: GenerationJob[]
  selectedId: string | null
  onOpen: (job: GenerationJob) => void
  onDelete: (job: GenerationJob) => void
  onResume: (job: GenerationJob) => void
}) {
  return (
    <main className="page-content">
      <div className="page-title-row">
        <div>
          <p className="eyebrow">LOCAL LIBRARY</p>
          <h1>Generations</h1>
          <p className="page-subtitle">Your models and source images stay on this Mac.</p>
        </div>
        <span className="count-label">
          {jobs.length} {jobs.length === 1 ? 'generation' : 'generations'}
        </span>
      </div>
      {!jobs.length ? (
        <div className="empty-history">
          <FolderClock size={25} />
          <b>No generations yet</b>
          <span>Your finished models will be saved here.</span>
        </div>
      ) : (
        <div className="history-table">
          <div className="history-table-heading">
            <span>GENERATION</span>
            <span>CREATED</span>
            <span>STATUS</span>
            <span>SETTINGS</span>
            <span />
          </div>
          {jobs.map((job) => (
            <div className={`history-row ${selectedId === job.id ? 'selected' : ''}`} key={job.id}>
              <button className="history-source" onClick={() => onOpen(job)}>
                <span className="history-thumb">
                  <img src={`/api/jobs/${job.id}/original`} alt="" />
                </span>
                <span>
                  <b>{job.original_name}</b>
                  <small>
                    {job.image.width} × {job.image.height} · {formatBytes(job.image.size_bytes)}
                  </small>
                </span>
              </button>
              <span className="history-date">{dateLabel(job.created_at)}</span>
              <span className={`history-status status-${job.status}`}>
                <i />
                {job.status}
              </span>
              <span className="history-settings">
                {job.settings.resolution} px ·{' '}
                {job.settings.quantize === 4 ? 'INT4' : job.settings.quantize === 8 ? 'INT8' : 'FP16'}
              </span>
              <div className="history-actions">
                {job.can_resume && (
                  <button
                    className="icon-button"
                    title="Resume from saved shape checkpoint"
                    aria-label="Resume generation"
                    onClick={() => onResume(job)}
                  >
                    <RotateCcw size={15} />
                  </button>
                )}
                {job.has_model && (
                  <a
                    className="icon-button"
                    title="Download GLB"
                    aria-label="Download GLB"
                    href={`/api/jobs/${job.id}/download`}
                    download
                  >
                    <Download size={15} />
                  </a>
                )}
                <button
                  className="icon-button danger-icon"
                  title="Delete generation"
                  aria-label="Delete generation"
                  onClick={() => onDelete(job)}
                >
                  <Trash2 size={15} />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </main>
  )
}

function StatusPage({ setup, jobs }: { setup: SetupStatus; jobs: GenerationJob[] }) {
  return (
    <main className="page-content status-page">
      <div className="page-title-row">
        <div>
          <p className="eyebrow">LOCAL RUNTIME</p>
          <h1>Model status</h1>
          <p className="page-subtitle">Inference, checkpoints, and machine resources.</p>
        </div>
        <span className="ready-badge">
          <CircleCheck size={14} /> Ready
        </span>
      </div>
      <div className="status-grid">
        <StatusCard
          title="Machine"
          icon={<Cpu size={17} />}
          rows={[
            ['Architecture', setup.system.architecture],
            ['macOS', setup.system.macos ?? 'Unknown'],
            ['Runtime', 'Apple MLX / Metal'],
            ['Active device', setup.runtime.mlx_device ?? 'GPU'],
          ]}
        />
        <StatusCard
          title="Model files"
          icon={<Box size={17} />}
          rows={[
            ['Pixal3D', setup.models.pixal3d_available ? 'Available' : 'Missing'],
            ['DINOv3', setup.models.dinov3_available ? 'Available' : 'Missing'],
            ['NAF', setup.models.naf_available ? 'Available' : 'Missing'],
            [
              'Decoder fallbacks',
              setup.models.sparse_decoder_available && setup.models.texture_decoder_available
                ? 'Available'
                : 'Missing',
            ],
          ]}
        />
        <StatusCard
          title="Storage & history"
          icon={<HardDrive size={17} />}
          rows={[
            ['Free disk', `${(setup.storage.free_bytes / 1e9).toFixed(1)} GB`],
            ['Generations', `${jobs.length}`],
            ['Default resolution', '512 px'],
            ['Checkpoint recovery', 'shape_latent only'],
          ]}
        />
      </div>
      <div className="runtime-note">
        <Zap size={17} />
        <div>
          <b>Memory profile</b>
          <p>
            512 is the upstream-tested configuration for 16 GB unified memory. 1024 uses more memory and can
            run out on smaller machines. Process memory is sampled from the local worker while inference runs.
          </p>
        </div>
      </div>
    </main>
  )
}

function StatusCard({ title, icon, rows }: { title: string; icon: ReactNode; rows: [string, string][] }) {
  return (
    <section className="status-card">
      <h2>
        {icon}
        {title}
      </h2>
      {rows.map(([label, value]) => (
        <div className="status-row" key={label}>
          <span>{label}</span>
          <b>{value}</b>
        </div>
      ))}
    </section>
  )
}

function SettingsPage({
  settings,
  updateSetting,
  setup,
}: {
  settings: GenerationSettings
  updateSetting: <Key extends keyof GenerationSettings>(key: Key, value: GenerationSettings[Key]) => void
  setup: SetupStatus
}) {
  return (
    <main className="page-content settings-page">
      <div className="page-title-row">
        <div>
          <p className="eyebrow">STUDIO CONFIGURATION</p>
          <h1>Settings</h1>
          <p className="page-subtitle">Changes apply to your next generation.</p>
        </div>
      </div>
      <div className="settings-page-grid">
        <section className="settings-page-section">
          <h2>Generation</h2>
          <p>Model settings supported by the upstream Pixal3D-MLX CLI.</p>
          <SettingsPanel settings={settings} updateSetting={updateSetting} setup={setup} />
        </section>
        <section className="settings-page-section">
          <h2>Local data</h2>
          <p>Uploads, outputs, logs and checkpoints are stored under the local application data directory.</p>
          <div className="data-location">
            <HardDrive size={17} />
            <span>~/Library/Application Support/Pixal3D Studio</span>
          </div>
          <p>
            Hugging Face model weights remain in the standard local cache. No tokens are entered in this
            interface.
          </p>
        </section>
      </div>
    </main>
  )
}

function SetupScreen({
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

function SetupCheck({ label, detail, ok }: { label: string; detail: string; ok: boolean }) {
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

export default App
