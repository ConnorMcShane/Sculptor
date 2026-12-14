import { useState } from 'react'
import type { DragEvent } from 'react'
import { ChevronDown, ChevronUp, GripVertical, Image as ImageGlyph, ListOrdered, LoaderCircle, X } from 'lucide-react'
import { api, imageSettingsOf } from '../api'
import type { GenerationJob } from '../api'
import { dateLabel, formatDuration } from '../format'
import { moveInList } from '../queueOrder'

type JobQueueProps = {
  running: GenerationJob | null
  /** Queued jobs in run order. */
  queued: GenerationJob[]
  /** Newest finished jobs, shown below the queue. */
  completed: GenerationJob[]
  selectedId: string | null
  onOpen: (id: string) => void
  onCancelRunning: () => void
  onRemove: (job: GenerationJob) => void
  onReorder: (order: string[]) => void
}

function summary(job: GenerationJob) {
  const { resolution, target_faces } = job.settings
  return `${resolution} px · ${Math.round(target_faces / 1000)}k`
}

export function JobQueue({ running, queued, completed, selectedId, onOpen, onCancelRunning, onRemove, onReorder }: JobQueueProps) {
  const [dragId, setDragId] = useState<string | null>(null)
  // Insertion point while dragging: the item will land before this index.
  const [dropIndex, setDropIndex] = useState<number | null>(null)
  const ids = queued.map((job) => job.id)

  const reorder = (from: number, to: number) => {
    const next = moveInList(ids, from, to)
    if (next.some((id, index) => id !== ids[index])) onReorder(next)
  }

  const onDragOver = (event: DragEvent<HTMLLIElement>, index: number) => {
    if (!dragId) return
    event.preventDefault()
    event.dataTransfer.dropEffect = 'move'
    const box = event.currentTarget.getBoundingClientRect()
    setDropIndex(event.clientY < box.top + box.height / 2 ? index : index + 1)
  }

  const finishDrag = () => {
    setDragId(null)
    setDropIndex(null)
  }

  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    if (dragId && dropIndex !== null) reorder(ids.indexOf(dragId), dropIndex)
    finishDrag()
  }

  return (
    <section className="job-queue" aria-label="Generation queue">
      <header className="job-queue-header">
        <span>
          <ListOrdered size={15} /> Queue
        </span>
        <small>
          {queued.length ? `${queued.length} waiting` : running ? 'Nothing waiting' : 'Idle'}
        </small>
      </header>

      {running && (
        <div
          className={`queue-running ${selectedId === running.id ? 'is-selected' : ''}`}
          role="button"
          tabIndex={0}
          onClick={() => onOpen(running.id)}
          onKeyDown={(event) => event.key === 'Enter' && onOpen(running.id)}
        >
          <LoaderCircle className="spin" size={16} />
          <span className="queue-copy" title={running.original_name}>
            <b>{running.original_name}</b>
            <small>
              {running.stage} · {formatDuration(running.duration_seconds)}
            </small>
          </span>
          <button
            className="queue-icon-button"
            title="Cancel this generation"
            aria-label={`Cancel ${running.original_name}`}
            onClick={(event) => {
              event.stopPropagation()
              onCancelRunning()
            }}
          >
            <X size={14} />
          </button>
        </div>
      )}

      {queued.length > 0 ? (
        <ol className="queue-list" onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node)) setDropIndex(null)
        }}>
          {queued.map((job, index) => (
            <li
              key={job.id}
              className={[
                'queue-item',
                dragId === job.id ? 'is-dragging' : '',
                selectedId === job.id ? 'is-selected' : '',
                dropIndex === index && dragId !== job.id ? 'drop-before' : '',
                dropIndex === index + 1 && index === queued.length - 1 && dragId !== job.id ? 'drop-after' : '',
              ].join(' ')}
              draggable
              onDragStart={(event) => {
                setDragId(job.id)
                event.dataTransfer.effectAllowed = 'move'
                event.dataTransfer.setData('text/plain', job.id)
              }}
              onDragOver={(event) => onDragOver(event, index)}
              onDrop={onDrop}
              onDragEnd={finishDrag}
              onClick={() => onOpen(job.id)}
            >
              <span className="queue-grip" title="Drag to reorder" aria-hidden="true">
                <GripVertical size={15} />
              </span>
              <span className="queue-position">{index + 1}</span>
              {job.kind === 'image' ? (
                <span className="queue-thumb queue-thumb-image" aria-hidden="true">
                  <ImageGlyph size={16} />
                </span>
              ) : (
                <img className="queue-thumb" src={`/api/jobs/${job.id}/original`} alt="" draggable={false} />
              )}
              <span className="queue-copy" title={job.original_name}>
                <b>{job.original_name}</b>
                <small>{job.stage === 'Queued' ? summary(job) : job.stage}</small>
              </span>
              <span className="queue-actions">
                <button
                  className="queue-icon-button"
                  title="Move up"
                  aria-label={`Move ${job.original_name} up`}
                  disabled={index === 0}
                  onClick={(event) => {
                    event.stopPropagation()
                    reorder(index, index - 1)
                  }}
                >
                  <ChevronUp size={14} />
                </button>
                <button
                  className="queue-icon-button"
                  title="Move down"
                  aria-label={`Move ${job.original_name} down`}
                  disabled={index === queued.length - 1}
                  onClick={(event) => {
                    event.stopPropagation()
                    reorder(index, index + 2)
                  }}
                >
                  <ChevronDown size={14} />
                </button>
                <button
                  className="queue-icon-button queue-remove"
                  title="Remove from queue"
                  aria-label={`Remove ${job.original_name} from the queue`}
                  onClick={(event) => {
                    event.stopPropagation()
                    onRemove(job)
                  }}
                >
                  <X size={14} />
                </button>
              </span>
            </li>
          ))}
        </ol>
      ) : (
        !running && !completed.length && <p className="queue-empty">Generations you add wait here and run one after another.</p>
      )}
      {queued.length > 1 && <p className="queue-hint">Drag to reorder. Jobs run top to bottom.</p>}

      {completed.length > 0 && (
        <>
          <p className="queue-subhead">Completed</p>
          <ul className="queue-list">
            {completed.map((job) => {
              const isImage = job.kind === 'image'
              const thumb = isImage
                ? api.candidateUrl(job.id, job.candidates?.[0] ?? 1)
                : `/api/jobs/${job.id}/original`
              return (
                <li
                  key={job.id}
                  className={`queue-done ${selectedId === job.id ? 'is-selected' : ''}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => onOpen(job.id)}
                  onKeyDown={(event) => event.key === 'Enter' && onOpen(job.id)}
                >
                  <img className="queue-thumb" src={thumb} alt="" draggable={false} />
                  <span className="queue-copy" title={job.original_name}>
                    <b>{imageSettingsOf(job)?.prompt || job.original_name}</b>
                    <small>{isImage ? 'Image' : '3D model'} · {dateLabel(job.created_at)}</small>
                    {job.note && <small className="queue-note">{job.note}</small>}
                  </span>
                </li>
              )
            })}
          </ul>
        </>
      )}
    </section>
  )
}
