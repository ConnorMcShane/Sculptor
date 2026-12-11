import {
  Image as ImageGlyph,
  Download,
  FolderClock,
  RotateCcw,
  Trash2,
} from 'lucide-react'
import { api, imageSettingsOf } from '../api'
import type { GenerationJob } from '../api'
import { dateLabel, formatBytes } from '../format'

export function HistoryPage({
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
                  {job.kind === 'image' ? (
                    job.candidates?.includes(1) ? (
                      <img src={api.candidateUrl(job.id, 1)} alt="" />
                    ) : (
                      <ImageGlyph size={18} aria-hidden="true" />
                    )
                  ) : (
                    <img src={`/api/jobs/${job.id}/original`} alt="" />
                  )}
                </span>
                <span>
                  <b>{job.original_name}</b>
                  <small>
                    {job.kind === 'image'
                      ? `${imageSettingsOf(job)?.count ?? 0} image(s) · ${imageSettingsOf(job)?.width ?? '?'} × ${imageSettingsOf(job)?.height ?? '?'}`
                      : job.image ? `${job.image.width} × ${job.image.height} · ${formatBytes(job.image.size_bytes)}` : null}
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
