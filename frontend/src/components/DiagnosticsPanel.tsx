import {
  CircleAlert,
  Download,
} from 'lucide-react'
import type { MeshDiagnostics } from '../api'

export function DiagnosticsPanel({ diagnostics, jobId }: { diagnostics: MeshDiagnostics; jobId: string }) {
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
