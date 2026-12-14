import { useState } from 'react'
import { Download, Upload } from 'lucide-react'
import { api, imageSettingsOf } from '../api'
import { CANDIDATE_MIME } from './MakeImagePanel'
import type { GenerationJob } from '../api'

/** Candidate grid for a finished image job. Use as input loads the image into the photo tab; nothing starts. */
export function ImageCandidates({
  job,
  onUse,
}: {
  job: GenerationJob
  onUse: (index: number) => Promise<void>
}) {
  const settings = imageSettingsOf(job)
  const count = settings?.count ?? 0
  const made = new Set(job.candidates ?? [])
  const [busy, setBusy] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function use(index: number) {
    setBusy(index)
    setError(null)
    try {
      await onUse(index)
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Could not start the 3D job.')
    } finally {
      setBusy(null)
    }
  }

  return (
    <section className="candidate-view" aria-label="Image candidates">
      <div className="candidate-head">
        <span className="stage-kicker">IMAGES</span>
        <b>{settings?.prompt ?? job.original_name}</b>
        <small>
          Drag an image into Reference images to iterate on it.{' '}
          {settings ? `${settings.width} × ${settings.height} · seed ${settings.seed}` : null}
          {job.status === 'failed' && job.error ? ` · ${job.error}` : null}
        </small>
      </div>
      <ul className="candidate-grid">
        {Array.from({ length: count }, (_, position) => position + 1).map((index) => (
          <li className="candidate-tile" key={index}>
            {made.has(index) ? (
              <img
                src={api.candidateUrl(job.id, index)}
                alt={`Candidate ${index}`}
                draggable
                title="Drag into Reference images to iterate on it"
                onDragStart={(event) => {
                  event.dataTransfer.effectAllowed = 'copy'
                  event.dataTransfer.setData(CANDIDATE_MIME, JSON.stringify({ jobId: job.id, index }))
                  event.dataTransfer.setData('text/plain', `candidate-${index}.png`)
                }}
              />
            ) : (
              <div className="candidate-missing">Not made</div>
            )}
            <div className="candidate-actions">
              <button
                className="button button-secondary button-small"
                disabled={!made.has(index) || busy !== null}
                onClick={() => void use(index)}
              >
                <Upload size={14} /> {busy === index ? 'Starting…' : 'Use as input'}
              </button>
              {made.has(index) && (
                <a
                  className="button button-secondary button-small"
                  href={api.candidateUrl(job.id, index)}
                  download={`candidate-${index}.png`}
                >
                  <Download size={14} /> Download
                </a>
              )}
            </div>
          </li>
        ))}
      </ul>
      {error && <p className="inline-error" role="alert">{error}</p>}
    </section>
  )
}
