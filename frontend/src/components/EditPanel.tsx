import { useCallback, useEffect, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { api } from '../api'
import type { EditList, EditPick, EditVersion, GenerationJob } from '../api'

export const EDIT_INSTRUCTION_LIMIT = 1000
export const PICK_RADIUS = 0.08
const POLL_MS = 2000
const SAW_VIEWS = ['before_sheet', 'after_1_sheet', 'after_2_sheet'] as const

export function editPreviewLabel(number: number): string {
  return `Previewing v${String(number).padStart(3, '0')}, not saved`
}

function versionName(number: number): string {
  return `v${String(number).padStart(3, '0')}`
}

function sizeLine(version: EditVersion): string | null {
  const before = version.size_mm_before
  const after = version.size_mm_after
  if (!before || !after) return null
  const fmt = (size: { x: number; y: number; z: number }) =>
    `${size.x.toFixed(0)} × ${size.y.toFixed(0)} × ${size.z.toFixed(0)} mm`
  return `${fmt(before)} → ${fmt(after)}`
}

function textureBadge(version: EditVersion): string | null {
  const plain = version.untextured_area_pct < 1 && version.untextured_area_pct > 0
    ? '<1' : version.untextured_area_pct.toFixed(0)
  if (version.texture === 'patched') return `texture kept, ${plain}% new plain colour`
  if (version.texture === 'baked') return `texture re-baked, ${plain}% plain colour`
  return null
}

function VersionRow({
  jobId,
  version,
  previewing,
  onPreview,
  onAccept,
  onDiscard,
  busy,
}: {
  jobId: string
  version: EditVersion
  previewing: boolean
  onPreview: () => void
  onAccept: () => void
  onDiscard: () => void
  busy: boolean
}) {
  const badge = textureBadge(version)
  const verdict = version.self_check[version.self_check.length - 1]
  const size = sizeLine(version)
  const playable = version.status === 'ready'
  return (
    <li className={`edit-version edit-version-${version.status}`} data-version={version.number}>
      <div className="edit-version-head">
        <b>{versionName(version.number)}</b>
        <span className="edit-instruction">{version.instruction}</span>
      </div>
      {version.status === 'failed' ? (
        <p className="edit-error" role="alert">{version.error ?? 'This edit failed.'}</p>
      ) : (
        <p className="edit-note">{version.note || (version.status === 'no_change' ? 'No change was made.' : '')}</p>
      )}
      {size && <p className="edit-size">{size}</p>}
      {badge && <span className="edit-badge">{badge}</span>}
      {verdict && (
        <p className={`edit-check ${verdict.verdict === 'YES' ? 'pass' : 'fail'}`}>
          {verdict.verdict === 'YES' ? '✓ Self-check passed' : `✗ Self-check: ${verdict.reason}`}
        </p>
      )}
      {version.tool_calls.length > 0 && (
        <details className="edit-calls">
          <summary>Tool calls ({version.tool_calls.length})</summary>
          <ul>
            {version.tool_calls.map((call, index) => (
              <li key={index}>
                <code>{call.name ?? 'bad call'}</code>
                {call.arguments && <> {JSON.stringify(call.arguments)}</>}
                {call.ok === false || call.error ? <span className="edit-call-error"> · {call.error}</span> : null}
                {call.summary ? <span> · {call.summary}</span> : null}
              </li>
            ))}
          </ul>
        </details>
      )}
      {version.status === 'ready' && (
        <details className="edit-saw">
          <summary>What the AI saw</summary>
          <div className="edit-saw-grid">
            {SAW_VIEWS.map((name) => (
              <img
                key={name}
                src={api.editViewUrl(jobId, version.number, name)}
                alt={`${versionName(version.number)} ${name.replace(/_/g, ' ')}`}
                onError={(event) => { event.currentTarget.style.display = 'none' }}
              />
            ))}
          </div>
        </details>
      )}
      <div className="edit-actions">
        {playable && (
          <button className="button button-small" aria-pressed={previewing} disabled={busy} onClick={onPreview}>
            {previewing ? 'Stop preview' : 'Preview'}
          </button>
        )}
        {playable && (
          <button className="button button-small" disabled={busy} onClick={onAccept}>Accept</button>
        )}
        <button className="button button-small" disabled={busy} onClick={onDiscard}>Discard</button>
      </div>
    </li>
  )
}

export function EditPanel({
  job,
  pick,
  onPickChange,
  previewing,
  onPreview,
  onChanged,
}: {
  job: GenerationJob
  pick: EditPick | null
  onPickChange: (pick: EditPick | null) => void
  previewing: number | null
  onPreview: (number: number | null) => void
  onChanged: () => void
}) {
  const [list, setList] = useState<EditList | null>(null)
  const [text, setText] = useState('')
  const [usePick, setUsePick] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      setList(await api.listEdits(job.id))
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Could not load the edits.')
    }
  }, [job.id])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const pending = list?.pending.length ?? 0
  useEffect(() => {
    if (!pending) return undefined
    const timer = window.setInterval(() => void refresh(), POLL_MS)
    return () => window.clearInterval(timer)
  }, [pending, refresh])

  useEffect(() => {
    if (!pick) setUsePick(false)
  }, [pick])

  async function send() {
    const instruction = text.trim()
    if (!instruction || busy) return
    setBusy(true)
    setError(null)
    try {
      await api.createEdit(job.id, {
        instruction,
        ...(usePick && pick ? { pick } : {}),
      })
      setText('')
      await refresh()
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The edit could not be queued.')
    } finally {
      setBusy(false)
    }
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void send()
    }
  }

  async function accept(number: number) {
    setBusy(true)
    setError(null)
    try {
      await api.acceptEdit(job.id, number)
      if (previewing === number) onPreview(null)
      await refresh()
      onChanged()
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The version could not be accepted.')
    } finally {
      setBusy(false)
    }
  }

  async function discard(number: number) {
    setBusy(true)
    setError(null)
    try {
      await api.discardEdit(job.id, number)
      if (previewing === number) onPreview(null)
      await refresh()
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The version could not be discarded.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="edit-panel" aria-label="Edit with AI">
      <div className="edit-panel-head">
        <span className="stage-kicker">EDIT WITH AI</span>
      </div>
      <label className="edit-field">
        <span className="sr-only">Instruction</span>
        <textarea
          value={text}
          maxLength={EDIT_INSTRUCTION_LIMIT}
          placeholder="Make it 80 mm tall, add a round base, smooth the head…"
          onChange={(event) => setText(event.target.value)}
          onKeyDown={onKeyDown}
          rows={2}
        />
      </label>
      <label className="edit-pick">
        <input
          type="checkbox"
          checked={usePick}
          disabled={!pick}
          onChange={(event) => setUsePick(event.target.checked)}
        />
        Use picked point {pick ? '' : '(click the model first)'}
      </label>
      {pick && (
        <button className="button button-small" onClick={() => onPickChange(null)}>Clear pick</button>
      )}
      <button className="button button-small" disabled={busy || !text.trim()} onClick={() => void send()}>
        Send
      </button>
      {error && <p className="inline-error" role="alert">{error}</p>}
      {list && list.pending.length > 0 && (
        <ul className="edit-pending">
          {list.pending.map((item) => (
            <li key={item.id}>
              Edit: {item.instruction.slice(0, 40)} <span>{item.status === 'running' ? item.stage : 'Queued'}</span>
            </li>
          ))}
        </ul>
      )}
      {list && list.versions.length > 0 && (
        <ol className="edit-versions">
          {[...list.versions].reverse().map((version) => (
            <VersionRow
              key={version.number}
              jobId={job.id}
              version={version}
              previewing={previewing === version.number}
              busy={busy}
              onPreview={() => onPreview(previewing === version.number ? null : version.number)}
              onAccept={() => void accept(version.number)}
              onDiscard={() => void discard(version.number)}
            />
          ))}
        </ol>
      )}
    </section>
  )
}
