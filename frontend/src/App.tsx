import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import type { ReactNode } from 'react'
import {
  Box,
  Image as ImageGlyph,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  Cpu,
  Download,
  FileArchive,
  FolderClock,
  Image as ImageIcon,
  ImageOff,
  ImagePlus,
  ListPlus,
  LoaderCircle,
  Menu,
  Moon,
  Move3d,
  Paintbrush,
  RotateCcw,
  Settings2,
  Sparkles,
  Sun,
} from 'lucide-react'
import { api } from './api'
import type { EditPick, GenerationJob, GenerationSettings, ImageRequest, MeshDiagnostics, SetupProgress, SetupStatus } from './api'
import { ImageCandidates } from './components/ImageCandidates'
import { MakeImagePanel } from './components/MakeImagePanel'
import { EditPanel, PICK_RADIUS, editPreviewLabel } from './components/EditPanel'
import { ImageCropper } from './ImageCropper'
import { SculptToolbar } from './components/SculptToolbar'
import { JobQueue } from './components/JobQueue'
import { DEFAULT_SCULPT_SETTINGS, stepSize } from './sculpt/brushes'
import type { SculptSettings } from './sculpt/brushes'
import { SculptSession } from './sculpt/session'
import { useSculptShortcuts } from './sculpt/useSculptShortcuts'
import type { CameraView, ModelStats, StudioLight } from './ModelViewer'
import { formatDuration, dateLabel, errorText } from './format'
import { UploadPanel } from './components/UploadPanel'
import { HardwareStatus, SettingsPanel } from './components/SettingsPanel'
import { GenerationProgress } from './components/GenerationProgress'
import { DiagnosticsPanel } from './components/DiagnosticsPanel'
import { HistoryPage } from './pages/HistoryPage'
import { StatusPage } from './pages/StatusPage'
import { SettingsPage } from './pages/SettingsPage'
import { SetupScreen } from './pages/SetupScreen'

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
  // Left rail: photo to 3D (the existing flow) or making images locally.
  const [inputMode, setInputMode] = useState<'photo' | 'image'>('photo')
  // The point picked on the model for an edit, and the version shown instead of the model.
  const [editPick, setEditPick] = useState<EditPick | null>(null)
  const [preview, setPreview] = useState<{ jobId: string; number: number } | null>(null)
  const previewing = preview && preview.jobId === selectedId ? preview.number : null
  // An edit version to show once its parent job is selected (set when an edit is opened).
  const pendingVersion = useRef<{ jobId: string; number: number } | null>(null)
  useEffect(() => {
    setEditPick(null)
    const pending = pendingVersion.current
    pendingVersion.current = null
    setPreview(pending && pending.jobId === selectedId ? pending : null)
  }, [selectedId])
  // The image job just submitted: when it finishes, its candidates open in the viewport.
  const [watchedImageId, setWatchedImageId] = useState<string | null>(null)
  const [settings, setSettings] = useState<GenerationSettings>(defaultSettings)
  const [openedAt, setOpenedAt] = useState(0)
  const [file, setFile] = useState<File | null>(null)
  const [originalFile, setOriginalFile] = useState<File | null>(null)
  const [isCropping, setIsCropping] = useState(false)
  const [isSelectingRegion, setIsSelectingRegion] = useState(false)
  const [imageUrl, setImageUrl] = useState<string | null>(null)
  const [imageMetadata, setImageMetadata] = useState<{ width: number; height: number } | null>(null)
  const [imageError, setImageError] = useState<string | null>(null)
  const [isValidating, setIsValidating] = useState(false)
  const [isDragging, setIsDragging] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [wireframe, setWireframe] = useState(false)
  const [showTexture, setShowTexture] = useState(true)
  const [sculptMode, setSculptMode] = useState(false)
  const [sculptSettings, setSculptSettings] = useState<SculptSettings>(DEFAULT_SCULPT_SETTINGS)
  const [isSavingSculpt, setIsSavingSculpt] = useState(false)
  const [cameraView, setCameraView] = useState<CameraView>('front')
  const [light, setLight] = useState<StudioLight>('balanced')
  const [background, setBackground] = useState('#202526')
  const [modelStats, setModelStats] = useState<{ jobId: string; stats: ModelStats } | null>(null)
  const [diagnostics, setDiagnostics] = useState<{ jobId: string; value: MeshDiagnostics } | null>(null)
  const [isConverting, setIsConverting] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  const selectedJob = useMemo(() => jobs.find((job) => job.id === selectedId) ?? null, [jobs, selectedId])
  const activeJob = jobs.find((job) => job.status === 'running') ?? null
  const queuedJobs = useMemo(
    () => jobs.filter((job) => job.status === 'queued').sort((a, b) => (a.queue_position ?? 0) - (b.queue_position ?? 0)),
    [jobs],
  )
  // Newest finished generations, both kinds, shown under the queue.
  const completedJobs = useMemo(
    () => jobs
      .filter((job) => job.status === 'completed')
      .sort((a, b) => b.created_at.localeCompare(a.created_at))
      .slice(0, 8),
    [jobs],
  )
  useEffect(() => {
    if (!watchedImageId) return
    const watched = jobs.find((job) => job.id === watchedImageId)
    if (!watched || watched.status === 'running' || watched.status === 'queued') return
    setWatchedImageId(null)
    // Only take the viewport if the user has not picked something else meanwhile.
    if (selectedId === null) {
      setSelectedId(watched.id)
      setInputMode('image')
    }
  }, [jobs, watchedImageId, selectedId])
  const visibleModelStats = modelStats && modelStats.jobId === selectedJob?.id ? modelStats.stats : null
  const visibleDiagnostics = diagnostics && diagnostics.jobId === selectedJob?.id ? diagnostics.value : null
  const setupReady = setup?.ready
  // One sculpt session per loaded model file; a save or re-bake starts a new one.
  const sculptKey = selectedJob?.has_model ? `${selectedJob.id}:${selectedJob.model_version}` : null
  const sculptSession = useMemo(() => (sculptKey ? new SculptSession() : null), [sculptKey])
  const sculptState = useSyncExternalStore(
    useCallback((listener: () => void) => sculptSession?.subscribe(listener) ?? (() => {}), [sculptSession]),
    () => sculptSession?.getState() ?? null,
  )
  const sculptModified = Boolean(sculptState?.modified)
  const canSculpt = Boolean(selectedJob?.has_model && selectedJob.status !== 'running')
  const sculptActive = sculptMode && canSculpt
  const undoSculpt = useCallback(() => sculptSession?.undo(), [sculptSession])
  const redoSculpt = useCallback(() => sculptSession?.redo(), [sculptSession])
  const resizeBrush = useCallback(
    (steps: number) => setSculptSettings((current) => ({ ...current, size: stepSize(current.size, steps) })),
    [],
  )
  useSculptShortcuts({ enabled: sculptActive, setSettings: setSculptSettings, onUndo: undoSculpt, onRedo: redoSculpt })
  useEffect(() => {
    if (!sculptModified) return
    const warn = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [sculptModified])
  const jobPollInterval = activeJob || queuedJobs.length ? 1200 : 5000
  const onViewerStats = useCallback(
    (stats: ModelStats) => {
      if (selectedId) setModelStats({ jobId: selectedId, stats })
    },
    [selectedId],
  )

  /** On load an edit is shown as its parent model at that version, as opening it from the queue does. */
  function selectJobOnLoad(job: GenerationJob, all: GenerationJob[]) {
    if (job.kind === 'edit') {
      const { parent, version } = job.settings as unknown as { parent: string; version: number }
      if (all.some((item) => item.id === parent)) {
        pendingVersion.current = { jobId: parent, number: version }
        setSelectedId(parent)
        return
      }
    }
    setSelectedId(job.id)
  }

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
        const chosen = active ?? nextJobs.find((job) => job.id === saved) ?? nextJobs[0]
        if (chosen) selectJobOnLoad(chosen, nextJobs)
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

  function confirmDiscardSculpt() {
    return !sculptModified || window.confirm('Discard unsaved sculpt changes?')
  }

  async function loadFile(nextFile: File | undefined) {
    if (!nextFile || !confirmDiscardSculpt()) return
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
    if (!confirmDiscardSculpt()) return
    setSculptMode(false)
    setPage('studio')
    setSelectedId(null)
    clearUpload()
  }

  /** The newest job of one kind: images for Make image, 3D models for Photo → 3D. */
  function newestOfKind(kind: 'image' | 'photo') {
    const matching = jobs
      .filter((job) => (job.kind === 'image') === (kind === 'image'))
      .sort((a, b) => b.created_at.localeCompare(a.created_at))
    return matching[0]?.id ?? null
  }

  /** Switching tab swaps the preview to a job of that tab's kind, so images and models never share it. */
  function switchMode(mode: 'photo' | 'image') {
    if (mode === inputMode) return
    const keep = selectedJob && (selectedJob.kind === 'image') === (mode === 'image') ? selectedJob.id : null
    const next = keep ?? newestOfKind(mode)
    if (next !== selectedId && !confirmDiscardSculpt()) return
    if (next !== selectedId) setSculptMode(false)
    setInputMode(mode)
    setSelectedId(next)
  }

  /** Opening a 2D→3D job loads its photo and settings, so they can be changed and generated again. */
  async function loadJobInputs(job: GenerationJob) {
    setSettings({ ...defaultSettings, ...(job.settings as unknown as Partial<GenerationSettings>) })
    try {
      const response = await fetch(`/api/jobs/${job.id}/original`, { cache: 'no-cache' })
      if (!response.ok) return
      const blob = await response.blob()
      const source = new File([blob], job.original_name, { type: blob.type || 'image/png' })
      setOriginalFile(source)
      await acceptFile(source)
    } catch (error) {
      setActionError(errorText(error))
    }
  }

  function openJob(jobId: string) {
    const requested = jobs.find((job) => job.id === jobId)
    if (requested?.kind === 'edit') {
      // An edit is not a model of its own: it is one version of its parent, so open the parent at that version.
      const { parent, version } = requested.settings as unknown as { parent: string; version: number }
      if (jobs.some((job) => job.id === parent)) {
        if (parent !== selectedId && !confirmDiscardSculpt()) return
        const target = { jobId: parent, number: version }
        if (parent === selectedId) setPreview(target)
        else pendingVersion.current = target
        openJob(parent)
        return
      }
    }
    if (jobId !== selectedId && !confirmDiscardSculpt()) return
    if (jobId !== selectedId) setSculptMode(false)
    setSelectedId(jobId)
    setPage('studio')
    const opened = jobs.find((job) => job.id === jobId)
    setInputMode(opened?.kind === 'image' ? 'image' : 'photo')
    setOpenedAt(Date.now())
    clearUpload()
    if (opened && opened.kind === 'shape') void loadJobInputs(opened)
  }

  async function makeImages(input: ImageRequest) {
    setActionError(null)
    const job = await api.makeImages(input)
    setJobs((current) => [job, ...current.filter((item) => item.id !== job.id)])
    // As with a photo, the viewport follows the running job while the form stays open.
    setSelectedId(null)
    setWatchedImageId(job.id)
    setPage('studio')
  }

  /** Loads a candidate into the photo upload, ready for its settings and a manual Generate. */
  async function takeCandidate(job: GenerationJob, index: number) {
    setActionError(null)
    try {
      const response = await fetch(api.candidateUrl(job.id, index), { cache: 'no-cache' })
      if (!response.ok) throw new Error('Could not load that image.')
      const blob = await response.blob()
      if (!confirmDiscardSculpt()) return
      const picked = new File([blob], `candidate-${index}.png`, { type: blob.type || 'image/png' })
      setInputMode('photo')
      setSelectedId(null)
      setOriginalFile(picked)
      await acceptFile(picked)
      setPage('studio')
    } catch (error) {
      setActionError(errorText(error))
    }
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
    if (!file || !imageMetadata) return
    setActionError(null)
    try {
      const job = await api.generate(file, settings)
      setJobs((current) => [job, ...current.filter((item) => item.id !== job.id)])
      // The upload box stays open for the next image. With nothing selected the
      // viewport follows the running job, and the queue panel lists the rest.
      setSelectedId(null)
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

  async function reorderQueue(order: string[]) {
    // Show the new order at once; the server's answer replaces it.
    setJobs((current) =>
      current.map((item) => (order.includes(item.id) ? { ...item, queue_position: order.indexOf(item.id) + 1 } : item)),
    )
    try {
      const queued = await api.reorderQueue(order)
      setJobs((current) => current.map((item) => queued.find((next) => next.id === item.id) ?? item))
    } catch (error) {
      setActionError(errorText(error))
      api.jobs().then(setJobs).catch(() => undefined)
    }
  }

  async function removeFromQueue(job: GenerationJob) {
    try {
      await api.remove(job.id)
      setJobs((current) => current.filter((item) => item.id !== job.id))
      if (selectedId === job.id) setSelectedId(null)
    } catch (error) {
      setActionError(errorText(error))
      api.jobs().then(setJobs).catch(() => undefined)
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

  async function refineRegion(job: GenerationJob, box: [number, number, number, number]) {
    setIsSelectingRegion(false)
    setActionError(null)
    try {
      const next = await api.refineRegion(job.id, box)
      setJobs((current) => current.map((item) => (item.id === next.id ? next : item)))
    } catch (error) {
      setActionError(errorText(error))
    }
  }

  function resetSculpt() {
    if (!sculptSession || !window.confirm('Reset the mesh? Every stroke since sculpting began will be discarded.')) return
    sculptSession.reset()
  }

  async function saveSculpt() {
    if (!sculptSession || !selectedJob) return
    setIsSavingSculpt(true)
    setActionError(null)
    try {
      const glb = await sculptSession.exportGLB()
      const next = await api.saveModel(selectedJob.id, glb)
      setJobs((current) => current.map((item) => (item.id === next.id ? next : item)))
    } catch (error) {
      setActionError(errorText(error))
    } finally {
      setIsSavingSculpt(false)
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
                <b>
                  {job.kind === 'image' && <ImageGlyph size={12} aria-hidden="true" />} {job.original_name}
                </b>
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
                <i /> Generation running{queuedJobs.length ? ` · ${queuedJobs.length} queued` : ''}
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
              <div className="input-mode" role="group" aria-label="Input">
                <button
                  aria-pressed={inputMode === 'image'}
                  className={inputMode === 'image' ? 'selected' : ''}
                  onClick={() => switchMode('image')}
                >
                  Make image
                </button>
                <button
                  aria-pressed={inputMode === 'photo'}
                  className={inputMode === 'photo' ? 'selected' : ''}
                  onClick={() => switchMode('photo')}
                >
                  Photo → 3D
                </button>
              </div>
              {inputMode === 'image' ? (
                <MakeImagePanel
                  busy={Boolean(activeJob || queuedJobs.length)}
                  onSubmit={makeImages}
                  source={selectedJob?.kind === 'image' ? selectedJob : null}
                  loadKey={openedAt}
                />
              ) : (
              <>
              <UploadPanel
                sourceJob={selectedJob?.kind === 'image' ? null : selectedJob}
                onReuse={() => selectedJob && reuseSource(selectedJob)}
                onRefine={() => setIsSelectingRegion(true)}
                refineDisabled={Boolean(activeJob)}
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
              <button
                className="button button-generate"
                disabled={!file || !imageMetadata || isValidating}
                onClick={generate}
              >
                {activeJob || queuedJobs.length ? <ListPlus size={17} /> : <Sparkles size={17} />}
                {activeJob || queuedJobs.length ? 'Add to queue' : 'Generate model'}
                <span>↗</span>
              </button>
              {actionError && (
                <p className="inline-error" role="alert">
                  {actionError}
                </p>
              )}
              <div className="input-tip">
                <CircleAlert size={15} />
                <p>
                  Best results come from one clear subject. Busy backgrounds or multiple views may merge into
                  a single shape.
                </p>
              </div>
              <SettingsPanel settings={settings} updateSetting={updateSetting} setup={setup} showHardware={false} />
              </>
              )}
              {inputMode === 'photo' && selectedJob?.kind !== 'image' && selectedJob?.status === 'completed' &&
                selectedJob.has_model && (
                <EditPanel
                  job={selectedJob}
                  pick={editPick}
                  onPickChange={setEditPick}
                  previewing={previewing}
                  onPreview={(number) => setPreview(number === null ? null : { jobId: selectedJob.id, number })}
                  onChanged={() => {
                    api.jobs().then(setJobs).catch(() => undefined)
                  }}
                />
              )}
              {inputMode === 'photo' && (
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
              )}
            </div>

            <section className="model-stage" aria-label="Generated model viewer">
              <div className="stage-toolbar">
                <div className="stage-title">
                  <span className="stage-kicker">VIEWPORT</span>
                  <b>{selectedJob?.original_name ?? 'Untitled object'}</b>
                  {previewing !== null && (
                    <span className="preview-label" role="status">{editPreviewLabel(previewing)}</span>
                  )}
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
                      className={`button button-small sculpt-toggle ${sculptActive ? 'active' : ''}`}
                      title="Sculpt mode: paint on the model to reshape it"
                      aria-pressed={sculptActive}
                      disabled={!canSculpt}
                      onClick={() => setSculptMode((value) => !value)}
                    >
                      <Paintbrush size={14} /> Sculpt
                      {sculptModified && <i className="unsaved-dot" title="Unsaved sculpt changes" />}
                    </button>
                    <button
                      className={`icon-button ${showTexture ? '' : 'active'}`}
                      title={showTexture ? 'Hide texture' : 'Show texture'}
                      aria-label={showTexture ? 'Hide texture' : 'Show texture'}
                      aria-pressed={!showTexture}
                      onClick={() => setShowTexture((value) => !value)}
                    >
                      {showTexture ? <ImageIcon size={16} /> : <ImageOff size={16} />}
                    </button>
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
                {sculptActive && sculptState && (
                  <SculptToolbar
                    settings={sculptSettings}
                    setSettings={setSculptSettings}
                    history={sculptState}
                    modified={sculptModified}
                    saving={isSavingSculpt}
                    onUndo={undoSculpt}
                    onRedo={redoSculpt}
                    onReset={resetSculpt}
                    onSave={() => void saveSculpt()}
                  />
                )}
                {selectedJob?.kind === 'image' && selectedJob.status !== 'running' && selectedJob.status !== 'queued' ? (
                  <ImageCandidates job={selectedJob} onUse={(index) => takeCandidate(selectedJob, index)} />
                ) : selectedJob?.status === 'running' ? (
                  <GenerationProgress job={selectedJob} onCancel={cancelGeneration} />
                ) : selectedJob?.status === 'queued' ? (
                  <div className="viewport-empty">
                    <span className="empty-overline">QUEUED · POSITION {selectedJob.queue_position}</span>
                    <b>{selectedJob.original_name} is waiting its turn</b>
                    <span>{selectedJob.stage === 'Queued' ? 'It starts when the jobs ahead of it finish.' : selectedJob.stage}</span>
                  </div>
                ) : selectedJob?.has_model ? (
                  <Suspense
                    fallback={
                      <div className="viewport-empty">
                        <span className="spinner" /> Loading 3D viewer
                      </div>
                    }
                  >
                    <ModelViewer
                      key={selectedJob.id}
                      url={previewing !== null
                        ? `${api.editModelUrl(selectedJob.id, previewing)}?v=${previewing}`
                        : `/api/jobs/${selectedJob.id}/download?v=${selectedJob.model_version}`}
                      wireframe={wireframe}
                      showTexture={showTexture}
                      sculpt={sculptSession && previewing === null ? {
                        session: sculptSession,
                        enabled: sculptActive,
                        settings: sculptSettings,
                        onResizeSteps: resizeBrush,
                      } : null}
                      background={background}
                      light={light}
                      view={cameraView}
                      onStats={onViewerStats}
                      onPick={sculptActive || previewing !== null
                        ? null
                        : (centre) => setEditPick({ centre, radius: PICK_RADIUS })}
                      pick={editPick?.centre ?? null}
                    />
                  </Suspense>
                ) : activeJob && (activeJob.kind === 'image') === (inputMode === 'image') ? (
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
            <aside className="queue-column" aria-label="Queue and hardware">
              <JobQueue
                running={activeJob}
                queued={queuedJobs}
                completed={completedJobs}
                selectedId={selectedId}
                onOpen={openJob}
                onCancelRunning={cancelGeneration}
                onRemove={removeFromQueue}
                onReorder={reorderQueue}
              />
              <HardwareStatus setup={setup} />
            </aside>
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
        {isSelectingRegion && selectedJob && (
          <ImageCropper
            mode="select"
            src={`/api/jobs/${selectedJob.id}/original`}
            fileName={selectedJob.original_name}
            onCancel={() => setIsSelectingRegion(false)}
            onSelect={(box) => void refineRegion(selectedJob, box)}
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

export default App
