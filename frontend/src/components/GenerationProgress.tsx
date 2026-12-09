import {
  Box,
  ChevronDown,
  X,
} from 'lucide-react'
import type { GenerationJob } from '../api'
import { formatBytes, formatDuration } from '../format'

export function GenerationProgress({ job, onCancel }: { job: GenerationJob; onCancel: () => void }) {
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

export function stageIsReached(stage: string, index: number) {
  const points = ['sparse structure', 'shape', 'geometry', 'texture', 'export', 'finalizing']
  const match = points.findIndex((point) => stage.toLowerCase().includes(point))
  return index < Math.max(match, 0)
}
