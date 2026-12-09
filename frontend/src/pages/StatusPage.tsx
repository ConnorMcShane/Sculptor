import type { ReactNode } from 'react'
import {
  Box,
  CircleCheck,
  Cpu,
  HardDrive,
  Zap,
} from 'lucide-react'
import type { GenerationJob, SetupStatus } from '../api'

export function StatusPage({ setup, jobs }: { setup: SetupStatus; jobs: GenerationJob[] }) {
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
            ['MoGe camera', setup.models.moge_available ? 'Available' : 'Missing (default field of view)'],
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

export function StatusCard({ title, icon, rows }: { title: string; icon: ReactNode; rows: [string, string][] }) {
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
