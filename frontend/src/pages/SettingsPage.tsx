import {
  HardDrive,
} from 'lucide-react'
import type { GenerationSettings, SetupStatus } from '../api'
import { SettingsPanel } from '../components/SettingsPanel'

export function SettingsPage({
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
