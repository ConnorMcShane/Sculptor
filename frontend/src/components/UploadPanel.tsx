import type { RefObject } from 'react'
import {
  Crop,
  CircleCheck,
  ImagePlus,
  RotateCcw,
  ScanFace,
  Upload,
  X,
} from 'lucide-react'
import type { GenerationJob } from '../api'
import { formatBytes } from '../format'

// Measured on a 16 GB M-series Mac: about 16 min for the region, 6 min to merge.
export const REFINE_TOOLTIP =
  'Reconstructs the selected area on its own and blends it into the model. ' +
  'Improves likeness in that area; takes about 25 minutes.'

export function UploadPanel({
  sourceJob,
  onReuse,
  onRefine,
  refineDisabled = false,
  file,
  imageUrl,
  imageMetadata,
  isValidating,
  imageError,
  isDragging,
  fileInput,
  onFile,
  onDrag,
  onClear,
  onCrop,
  onResetCrop,
  isCropped,
}: {
  file: File | null
  imageUrl: string | null
  imageMetadata: { width: number; height: number } | null
  isValidating: boolean
  imageError: string | null
  isDragging: boolean
  fileInput: RefObject<HTMLInputElement | null>
  onFile: (file: File | undefined) => void
  onDrag: (dragging: boolean) => void
  onClear: () => void
  onCrop: () => void
  onResetCrop: () => void
  isCropped: boolean
  sourceJob: GenerationJob | null
  onReuse: () => void
  /** Opens the region selector; offered on a completed generation with checkpoints. */
  onRefine?: () => void
  refineDisabled?: boolean
}) {
  if (sourceJob) {
    // Viewing a past render: show the image that produced it, read-only.
    return (
      <section className="upload-panel">
        <div className="uploaded-image">
          <img src={`/api/jobs/${sourceJob.id}/original`} alt="Source image for the selected generation" />
          <div className="uploaded-image-actions">
            <button title="Use as new source" aria-label="Use as new source" onClick={onReuse}>
              <Upload size={15} />
            </button>
          </div>
          <div className="image-caption">
            <span>{sourceJob.original_name}</span>
            <b>
              {sourceJob.image ? `${sourceJob.image.width} × ${sourceJob.image.height} · ` : ''}source of this render
            </b>
          </div>
        </div>
        <div className="upload-meta">
          <CircleCheck size={14} /> Showing the source for the selected generation
        </div>
        {onRefine && sourceJob.status === 'completed' && sourceJob.has_model && (
          <div className="refine-row">
            <button
              className="button button-secondary button-small"
              disabled={refineDisabled}
              onClick={onRefine}
              title={REFINE_TOOLTIP}
            >
              <ScanFace size={14} /> Refine a region
            </button>
            {sourceJob.detail && (
              <span>
                Refined {Math.round(sourceJob.detail.box[2] - sourceJob.detail.box[0])} ×{' '}
                {Math.round(sourceJob.detail.box[3] - sourceJob.detail.box[1])} px region
              </span>
            )}
          </div>
        )}
      </section>
    )
  }
  return (
    <section
      className={`upload-panel ${isDragging ? 'dragging' : ''}`}
      onDragOver={(event) => {
        event.preventDefault()
        onDrag(true)
      }}
      onDragLeave={() => onDrag(false)}
      onDrop={(event) => {
        event.preventDefault()
        onDrag(false)
        onFile(event.dataTransfer.files[0])
      }}
    >
      <input
        ref={fileInput}
        className="visually-hidden"
        type="file"
        accept="image/png,image/jpeg,image/webp"
        onChange={(event) => onFile(event.target.files?.[0])}
      />
      {imageUrl ? (
        <div className="uploaded-image">
          <img src={imageUrl} alt="Selected image for 3D generation" />
          <div className="uploaded-image-actions">
            <button title="Crop image" aria-label="Crop image" onClick={onCrop}>
              <Crop size={15} />
            </button>
            {isCropped && (
              <button title="Reset to original" aria-label="Reset to original" onClick={onResetCrop}>
                <RotateCcw size={15} />
              </button>
            )}
            <button
              title="Replace image"
              aria-label="Replace image"
              onClick={() => fileInput.current?.click()}
            >
              <Upload size={15} />
            </button>
            <button title="Remove image" aria-label="Remove image" onClick={onClear}>
              <X size={15} />
            </button>
          </div>
          <div className="image-caption">
            <span>{file?.name}</span>
            <b>{imageMetadata ? `${imageMetadata.width} × ${imageMetadata.height}` : 'Checking image'}</b>
          </div>
        </div>
      ) : (
        <button className="upload-dropzone" onClick={() => fileInput.current?.click()}>
          <span className="upload-icon">
            <Upload size={19} />
          </span>
          <b>{isDragging ? 'Release to add image' : 'Drop your image here'}</b>
          <span>
            or <u>browse files</u>
          </span>
          <small>
            PNG · JPEG · WEBP <i /> UP TO 20 MB
          </small>
        </button>
      )}
      <div className="upload-meta">
        {isValidating ? (
          <>
            <span className="spinner small-spinner" /> Validating image
          </>
        ) : imageError ? (
          <span className="field-error">{imageError}</span>
        ) : file && imageMetadata ? (
          <>
            <CircleCheck size={14} /> {formatBytes(file.size)} · ready to generate
          </>
        ) : (
          <>
            <ImagePlus size={14} /> Add one source image
          </>
        )}
      </div>
    </section>
  )
}
