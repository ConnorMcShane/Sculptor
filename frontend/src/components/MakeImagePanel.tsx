import { useEffect, useState } from 'react'
import type { DragEvent, FormEvent } from 'react'
import { ChevronDown, ImagePlus, ListPlus, Sparkles, X } from 'lucide-react'
import { api, IMAGE_PROMPT_LIMIT, IMAGE_REFERENCE_LIMIT, imageSettingsOf } from '../api'
import type { GenerationJob, ImageRequest } from '../api'

/** Drag data for a generated candidate: JSON with its job id and candidate number. */
export const CANDIDATE_MIME = 'application/x-sculptor-candidate'

export const REFERENCE_LIMIT_MESSAGE = `Use at most ${IMAGE_REFERENCE_LIMIT} reference images.`

/** Adds files to the references without going over the limit. Refused files are reported. */
export function addReferences(current: File[], incoming: File[]): { refs: File[]; refused: boolean } {
  const room = Math.max(0, IMAGE_REFERENCE_LIMIT - current.length)
  const accepted = incoming.slice(0, room)
  return { refs: [...current, ...accepted], refused: incoming.length > room }
}

/** Whether the make-image form can be sent. */
export function canSubmitImage(prompt: string): boolean {
  const trimmed = prompt.trim()
  return trimmed.length >= 1 && trimmed.length <= IMAGE_PROMPT_LIMIT
}

const ASPECTS: ImageRequest['aspect'][] = ['3:4', '1:1', '2:3']
const SIZES: ImageRequest['size'][] = [1024, 768, 512]

/** The left-rail form for making images locally. */
export function MakeImagePanel({
  busy,
  onSubmit,
  source = null,
  loadKey = 0,
}: {
  /** True while other jobs are running or queued, so the button says "Add to queue". */
  busy: boolean
  onSubmit: (input: ImageRequest) => Promise<void>
  /** An image job whose prompt, settings and references fill the form when loadKey changes. */
  source?: GenerationJob | null
  loadKey?: number
}) {
  const [prompt, setPrompt] = useState('')
  const [refs, setRefs] = useState<File[]>([])
  const [size, setSize] = useState<ImageRequest['size']>(1024)
  const [aspect, setAspect] = useState<ImageRequest['aspect']>('3:4')
  const [seedText, setSeedText] = useState('')
  const [refusedNote, setRefusedNote] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [previews, setPreviews] = useState<string[]>([])
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [dropping, setDropping] = useState(false)
  const [keepFace, setKeepFace] = useState(false)

  // Opening an image job fills the form with what it was made from, so it can be changed and queued again.
  useEffect(() => {
    const settings = source ? imageSettingsOf(source) : null
    if (!source || !settings) return
    let cancelled = false
    setPrompt(settings.prompt)
    setSize(settings.size)
    setAspect(settings.aspect)
    setSeedText(String(settings.seed))
    setKeepFace(Boolean(settings.keep_face))
    setRefusedNote(null)
    setError(null)
    void (async () => {
      const loaded: File[] = []
      for (let number = 1; number <= settings.refs; number += 1) {
        const response = await fetch(api.refUrl(source.id, number), { cache: 'no-cache' })
        if (!response.ok) break
        const blob = await response.blob()
        const suffix = blob.type === 'image/jpeg' ? 'jpg' : 'png'
        loaded.push(new File([blob], `reference-${number}.${suffix}`, { type: blob.type || 'image/png' }))
      }
      if (!cancelled) setRefs(loaded)
    })()
    return () => {
      cancelled = true
    }
    // Only a new open of a job reloads the form; job updates while it runs must not reset edits.
  }, [loadKey])

  useEffect(() => {
    const urls = refs.map((file) => URL.createObjectURL(file))
    setPreviews(urls)
    return () => urls.forEach((url) => URL.revokeObjectURL(url))
  }, [refs])

  const seed = seedText.trim() === '' ? null : Number(seedText)
  const seedValid = seed === null || (Number.isInteger(seed) && seed >= 0)
  const canSend = canSubmitImage(prompt) && seedValid && !submitting
  // Keeping the face needs a reference photo to take the face from.
  const keepFaceOn = keepFace && refs.length > 0

  function addFiles(files: File[]) {
    if (files.length === 0) return
    const result = addReferences(refs, files)
    setRefs(result.refs)
    setRefusedNote(result.refused ? REFERENCE_LIMIT_MESSAGE : null)
  }

  function accepts(event: DragEvent) {
    const types = Array.from(event.dataTransfer.types)
    return types.includes(CANDIDATE_MIME) || types.includes('Files')
  }

  /** A generated candidate becomes a reference image: it is fetched and added like an upload. */
  async function dropReference(event: DragEvent) {
    event.preventDefault()
    setDropping(false)
    const payload = event.dataTransfer.getData(CANDIDATE_MIME)
    if (!payload) {
      addFiles(Array.from(event.dataTransfer.files))
      return
    }
    try {
      const { jobId, index } = JSON.parse(payload) as { jobId: string; index: number }
      const response = await fetch(api.candidateUrl(jobId, index), { cache: 'no-cache' })
      if (!response.ok) throw new Error('Could not load that image.')
      const blob = await response.blob()
      addFiles([new File([blob], `candidate-${index}.png`, { type: blob.type || 'image/png' })])
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Could not load that image.')
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!canSend) return
    setSubmitting(true)
    setError(null)
    try {
      await onSubmit({ prompt, count: 1, size, aspect, seed, refs, keepFace: keepFaceOn })
      setPrompt('')
      setRefs([])
      setRefusedNote(null)
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Could not make the image.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <form className="image-form" onSubmit={submit} aria-label="Make image">
      <label className="image-field">
        <span>PROMPT</span>
        <textarea
          value={prompt}
          maxLength={IMAGE_PROMPT_LIMIT}
          rows={4}
          placeholder="A cheerful ceramic garden gnome, full body, plain white background, studio light"
          onChange={(event) => setPrompt(event.target.value)}
        />
        <small>{prompt.length} / {IMAGE_PROMPT_LIMIT}</small>
      </label>

      <div
        className={`image-field ${dropping ? 'is-drop' : ''}`}
        onDragOver={(event) => {
          if (!accepts(event)) return
          event.preventDefault()
          event.dataTransfer.dropEffect = 'copy'
          setDropping(true)
        }}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node)) setDropping(false)
        }}
        onDrop={(event) => void dropReference(event)}
      >
        <span>REFERENCES (OPTIONAL, UP TO {IMAGE_REFERENCE_LIMIT}) · drop a generated image here</span>
        <div className="ref-tray">
          {refs.map((file, index) => (
            <div className="ref-thumb" key={`${file.name}-${index}`}>
              {previews[index] && <img src={previews[index]} alt={`Reference ${index + 1}: ${file.name}`} />}
              <button
                type="button"
                aria-label={`Remove reference ${index + 1}`}
                onClick={() => setRefs(refs.filter((_, position) => position !== index))}
              >
                <X size={12} />
              </button>
            </div>
          ))}
          {refs.length < IMAGE_REFERENCE_LIMIT && (
            <label className="ref-add">
              <ImagePlus size={16} />
              <span>Add</span>
              <input
                className="visually-hidden"
                type="file"
                accept="image/png,image/jpeg,image/webp"
                multiple
                onChange={(event) => {
                  addFiles(Array.from(event.target.files ?? []))
                  event.target.value = ''
                }}
              />
            </label>
          )}
        </div>
        {refusedNote && <small className="field-error" role="alert">{refusedNote}</small>}
      </div>

      <label className={`keep-face ${refs.length === 0 ? 'is-disabled' : ''}`}>
        <input
          type="checkbox"
          checked={keepFaceOn}
          disabled={refs.length === 0}
          onChange={(event) => setKeepFace(event.target.checked)}
        />
        <span>Keep facial features</span>
      </label>
      {keepFaceOn && (
        <small className="image-note">
          Makes the image in two passes on the 9B model, then edits the face against a crop of your reference.
          About 15 minutes per image on this Mac.
        </small>
      )}

      <button className="button button-generate" type="submit" disabled={!canSend}>
        {busy ? <ListPlus size={17} /> : <Sparkles size={17} />}
        {busy ? 'Add to queue' : 'Make image'}
        <span>↗</span>
      </button>
      {error && <p className="inline-error" role="alert">{error}</p>}

      <div className="image-options image-settings">
        <label>
          <span>SIZE</span>
          <select value={size} onChange={(event) => setSize(Number(event.target.value) as ImageRequest['size'])}>
            {SIZES.map((value) => <option key={value} value={value}>{value} px</option>)}
          </select>
        </label>
        <label>
          <span>ASPECT</span>
          <select value={aspect} onChange={(event) => setAspect(event.target.value as ImageRequest['aspect'])}>
            {ASPECTS.map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
      </div>

      <button
        type="button"
        className="advanced-toggle"
        aria-expanded={advancedOpen}
        onClick={() => setAdvancedOpen((open) => !open)}
      >
        <span>Advanced options</span>
        <ChevronDown size={15} />
      </button>
      <div className={`advanced-options ${advancedOpen ? 'is-open' : ''}`}>
        <div className="image-options">
          <label>
            <span>SEED</span>
            <input
              inputMode="numeric"
              placeholder="Random"
              value={seedText}
              onChange={(event) => setSeedText(event.target.value.replace(/[^0-9]/g, ''))}
            />
          </label>
        </div>
      </div>
      {!seedValid && <small className="field-error">The seed must be a whole number.</small>}

      <p className="image-note">Runs on this Mac. Each image takes about 1 to 3 minutes at 1024 px.</p>
    </form>
  )
}
