// Sculpting engine: brush deformation on a welded copy of a triangle mesh.
//
// Pure TypeScript on typed arrays, with no three.js dependency, so the six
// brushes can be tested and benchmarked without WebGL. The viewer feeds it the
// geometry's position array, its world matrix and brush hits in world space,
// and copies changed vertices back with sync().
//
// Coordinate system: brush hits, radii, the radial centre, normals and
// displacements are all in world space, so a translated, rotated or
// non-uniformly scaled mesh sculpts the way it looks. Positions are stored in
// the mesh's local space and moved through the world matrix and its inverse.

export type BrushKind = 'expand' | 'contract' | 'thicken' | 'thin' | 'smooth' | 'normalize'
export type Falloff = 'smooth' | 'linear' | 'sharp'
export type CentreMode = 'bounds' | 'origin'

export type DabSettings = {
  brush: BrushKind
  /** Brush radius in world units. */
  radius: number
  /** 0 to 1. */
  strength: number
  falloff: Falloff
  /**
   * World-space viewing direction (camera into the scene). Expand and
   * Contract average only the normals facing the viewer, as Blender does,
   * so the far side of a thin part does not tip the push direction.
   */
  view?: ArrayLike<number>
}

export type StrokeRecord = {
  /** Welded vertex indices the stroke moved. */
  indices: Int32Array
  /** Local positions before and after, 3 per index. */
  before: Float32Array
  after: Float32Array
}

/** Per-dab displacement at full strength, as a share of the brush radius. */
export const MOVE_RATE = 0.03
/** Share of the gap to the mean radius closed per dab at full strength. */
export const NORMALIZE_RATE = 0.3
/** Smoothing kernel radius as a share of the brush radius. */
export const SMOOTH_KERNEL_SHARE = 0.5
/** Curvature-compensation kernel, as a multiple of the smoothing kernel. */
export const SMOOTH_BASE_SCALE = 2
/** The smoothing kernel is never narrower than this many mean edge lengths. */
const SMOOTH_KERNEL_EDGES = 2.5
/** Share of the surface's deviation from its blurred shape removed per dab at full strength. */
export const SMOOTH_RATE = 0.5
/** Share of the 1-ring tangential relaxation applied alongside. */
const SMOOTH_RELAX = 0.5
/** Opposite-facing kernel weight share where fold handling starts and is complete. */
const SMOOTH_FOLD_START = 0.1
const SMOOTH_FOLD_FULL = 0.4
/** Kernel samples aimed for within each kernel; denser meshes are subsampled. */
const SMOOTH_SAMPLES = 24
/**
 * Expand and Contract take their direction from normals within this share of
 * the brush radius (Blender's Normal Radius, default 0.5).
 */
export const AREA_NORMAL_RADIUS = 0.5
/** No vertex moves more than this share of the radius in one dab. */
export const MAX_DAB_SHARE = 0.25
/** A query covering more cells than this scans every vertex instead. */
const MAX_QUERY_CELLS = 200_000

/** Brush weight from the centre (t = 0, weight 1) to the edge (t = 1, weight 0). */
export function falloffWeight(falloff: Falloff, t: number): number {
  if (!(t < 1)) return 0
  if (t <= 0) return 1
  switch (falloff) {
    case 'linear':
      return 1 - t
    case 'sharp':
      return (1 - t) * (1 - t)
    default:
      return 1 - t * t * (3 - 2 * t)
  }
}

type Matrix = Float64Array

function identity(): Matrix {
  const m = new Float64Array(16)
  m[0] = m[5] = m[10] = m[15] = 1
  return m
}

/** Inverse of an affine column-major 4x4 matrix (as three.js stores it). */
function invertAffine(e: ArrayLike<number>): Matrix {
  const a = e[0], b = e[4], c = e[8]
  const d = e[1], f = e[5], g = e[9]
  const h = e[2], i = e[6], j = e[10]
  const A = f * j - g * i
  const B = -(d * j - g * h)
  const C = d * i - f * h
  const det = a * A + b * B + c * C
  if (!Number.isFinite(det) || Math.abs(det) < 1e-20) throw new Error('The mesh transform is not invertible.')
  const inv = 1 / det
  const r = new Float64Array(16)
  // Linear part: inverse of [[a b c][d f g][h i j]].
  const m00 = A * inv, m01 = -(b * j - c * i) * inv, m02 = (b * g - c * f) * inv
  const m10 = B * inv, m11 = (a * j - c * h) * inv, m12 = -(a * g - c * d) * inv
  const m20 = C * inv, m21 = -(a * i - b * h) * inv, m22 = (a * f - b * d) * inv
  r[0] = m00; r[4] = m01; r[8] = m02
  r[1] = m10; r[5] = m11; r[9] = m12
  r[2] = m20; r[6] = m21; r[10] = m22
  const tx = e[12], ty = e[13], tz = e[14]
  r[12] = -(m00 * tx + m01 * ty + m02 * tz)
  r[13] = -(m10 * tx + m11 * ty + m12 * tz)
  r[14] = -(m20 * tx + m21 * ty + m22 * tz)
  r[15] = 1
  return r
}

function growInt(a: Int32Array<ArrayBuffer>, need: number): Int32Array<ArrayBuffer> {
  if (need <= a.length) return a
  const next = new Int32Array(Math.max(need, a.length * 2))
  next.set(a)
  return next
}

function growFloat(a: Float32Array<ArrayBuffer>, need: number): Float32Array<ArrayBuffer> {
  if (need <= a.length) return a
  const next = new Float32Array(Math.max(need, a.length * 2))
  next.set(a)
  return next
}

function hashCell(x: number, y: number, z: number, mask: number): number {
  return (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & mask
}

/** Share of fold behaviour for a given share of opposite-facing kernel weight. */
function foldShare(opposite: number): number {
  const x = Math.min(1, Math.max(0, (opposite - SMOOTH_FOLD_START) / (SMOOTH_FOLD_FULL - SMOOTH_FOLD_START)))
  return x * x * (3 - 2 * x)
}

/** Kernel samples bucketed in a world-space hash grid (see SculptMesh.sampleGrid). */
interface SampleGrid {
  /** Pool entries sampled. */
  samples: Int32Array
  /** Cell size, equal to the kernel radius. */
  cell: number
  mask: number
  start: Int32Array
  items: Int32Array
  stamp: Int32Array
  tick: number
}

/** Build a compressed adjacency (start offsets and items) from per-item counts. */
function csrFromCounts(counts: Int32Array): Int32Array<ArrayBuffer> {
  const start = new Int32Array(counts.length + 1)
  for (let i = 0; i < counts.length; i++) start[i + 1] = start[i] + counts[i]
  return start
}

export class SculptMesh {
  /** Number of welded vertices. */
  readonly vertexCount: number
  /** Welded local positions and normals, 3 per vertex. */
  readonly positions: Float32Array
  readonly normals: Float32Array
  /** Welded triangles. */
  readonly faces: Int32Array

  private readonly geometryPositions: Float32Array
  private readonly geometryNormals: Float32Array | null
  private readonly groupStart: Int32Array
  private readonly groupItems: Int32Array
  private readonly vfStart: Int32Array
  private readonly vfItems: Int32Array
  private readonly nbStart: Int32Array
  private readonly nbItems: Int32Array
  private readonly original: Float32Array

  private matrix: Matrix = identity()
  private inverse: Matrix = identity()
  private readonly centre = new Float64Array(3)
  private centreMode: CentreMode

  // Spatial hash over gridPositions (positions when the grid was built).
  private readonly gridPositions: Float32Array
  private cellSize = 0
  private gridOrigin = new Float64Array(3)
  private tableMask = 0
  private cellStart = new Int32Array(1)
  private cellItems = new Int32Array(0)
  /** Furthest any vertex has moved since the grid was built (local units). */
  private slack = 0
  private readonly queryStamp: Int32Array
  private queryTick = 0

  // Current stroke: first-touch positions, for undo and Normalize's stable mean.
  private strokeId = 0
  private stroking = false
  private readonly touchStamp: Int32Array
  private readonly touchSlot: Int32Array
  private touched = new Int32Array(1024)
  private touchedBefore = new Float32Array(3072)
  private touchedCount = 0

  // Vertices whose positions or normals changed since the last sync.
  private readonly dirtyStamp: Uint8Array
  private dirty = new Int32Array(1024)
  private dirtyCount = 0
  private readonly ringStamp: Int32Array
  private ringTick = 0

  // Scratch buffers for one dab.
  private hits = new Int32Array(1024)
  private weights = new Float32Array(1024)
  private scratch = new Float64Array(3072)
  /** Mean world-space edge length of the original shape, measured on first use. */
  private worldEdge = -1
  private readonly current = new Float64Array(3)

  constructor(
    geometryPositions: Float32Array,
    index: ArrayLike<number> | null,
    options: { geometryNormals?: Float32Array | null; matrixWorld?: ArrayLike<number>; centre?: CentreMode } = {},
  ) {
    this.geometryPositions = geometryPositions
    this.geometryNormals = options.geometryNormals ?? null
    this.centreMode = options.centre ?? 'bounds'
    const geometryCount = geometryPositions.length / 3

    // Weld vertices that share a position exactly (a textured GLB splits them
    // at UV seams). Sculpting the welded copy keeps seams closed.
    const bits = new Uint32Array(geometryPositions.buffer, geometryPositions.byteOffset, geometryPositions.length)
    let tableSize = 1
    while (tableSize < geometryCount * 2) tableSize <<= 1
    const mask = tableSize - 1
    const table = new Int32Array(tableSize).fill(-1)
    const weldOf = new Int32Array(geometryCount)
    const firstOf: number[] = []
    const gp = geometryPositions
    for (let v = 0; v < geometryCount; v++) {
      // -0 and +0 are the same position but not the same bits; hash them as +0.
      const x = gp[3 * v] === 0 ? 0 : bits[3 * v]
      const y = gp[3 * v + 1] === 0 ? 0 : bits[3 * v + 1]
      const z = gp[3 * v + 2] === 0 ? 0 : bits[3 * v + 2]
      let slot = (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & mask
      for (;;) {
        const entry = table[slot]
        if (entry === -1) {
          table[slot] = firstOf.length
          weldOf[v] = firstOf.length
          firstOf.push(v)
          break
        }
        const u = firstOf[entry]
        if (gp[3 * u] === gp[3 * v] && gp[3 * u + 1] === gp[3 * v + 1] && gp[3 * u + 2] === gp[3 * v + 2]) {
          weldOf[v] = entry
          break
        }
        slot = (slot + 1) & mask
      }
    }
    const n = firstOf.length
    this.vertexCount = n
    this.positions = new Float32Array(3 * n)
    for (let w = 0; w < n; w++) {
      const v = firstOf[w]
      this.positions[3 * w] = geometryPositions[3 * v]
      this.positions[3 * w + 1] = geometryPositions[3 * v + 1]
      this.positions[3 * w + 2] = geometryPositions[3 * v + 2]
    }
    const groupCounts = new Int32Array(n)
    for (let v = 0; v < geometryCount; v++) groupCounts[weldOf[v]]++
    this.groupStart = csrFromCounts(groupCounts)
    this.groupItems = new Int32Array(geometryCount)
    const fill = this.groupStart.slice(0, n)
    for (let v = 0; v < geometryCount; v++) this.groupItems[fill[weldOf[v]]++] = v

    // Welded triangles; degenerate ones (two corners welded together) are dropped.
    const corners = index ? index.length : geometryCount
    const faces = new Int32Array(corners)
    let faceCount = 0
    for (let k = 0; k + 2 < corners; k += 3) {
      const a = weldOf[index ? index[k] : k]
      const b = weldOf[index ? index[k + 1] : k + 1]
      const c = weldOf[index ? index[k + 2] : k + 2]
      if (a === b || b === c || a === c) continue
      faces[3 * faceCount] = a
      faces[3 * faceCount + 1] = b
      faces[3 * faceCount + 2] = c
      faceCount++
    }
    this.faces = faces.slice(0, 3 * faceCount)

    // Vertex to face, and vertex to neighbour adjacency.
    const vfCounts = new Int32Array(n)
    for (let k = 0; k < this.faces.length; k++) vfCounts[this.faces[k]]++
    this.vfStart = csrFromCounts(vfCounts)
    this.vfItems = new Int32Array(this.faces.length)
    const vfFill = this.vfStart.slice(0, n)
    for (let f = 0; f < faceCount; f++) {
      for (let c = 0; c < 3; c++) {
        const v = this.faces[3 * f + c]
        this.vfItems[vfFill[v]++] = f
      }
    }
    const nbRaw = new Int32Array(2 * this.faces.length)
    const nbRawStart = csrFromCounts(vfCounts.map((count) => 2 * count))
    const nbFill = nbRawStart.slice(0, n)
    for (let f = 0; f < faceCount; f++) {
      const a = this.faces[3 * f], b = this.faces[3 * f + 1], c = this.faces[3 * f + 2]
      nbRaw[nbFill[a]++] = b; nbRaw[nbFill[a]++] = c
      nbRaw[nbFill[b]++] = c; nbRaw[nbFill[b]++] = a
      nbRaw[nbFill[c]++] = a; nbRaw[nbFill[c]++] = b
    }
    // Deduplicate each vertex's neighbours in place, then compact.
    const nbCounts = new Int32Array(n)
    for (let v = 0; v < n; v++) {
      const s = nbRawStart[v], e = nbRawStart[v + 1]
      const segment = nbRaw.subarray(s, e)
      segment.sort()
      let unique = 0
      for (let k = 0; k < segment.length; k++) {
        if (k === 0 || segment[k] !== segment[k - 1]) segment[unique++] = segment[k]
      }
      nbCounts[v] = unique
    }
    this.nbStart = csrFromCounts(nbCounts)
    this.nbItems = new Int32Array(this.nbStart[n])
    for (let v = 0; v < n; v++) {
      this.nbItems.set(nbRaw.subarray(nbRawStart[v], nbRawStart[v] + nbCounts[v]), this.nbStart[v])
    }

    this.original = this.positions.slice()
    this.gridPositions = this.positions.slice()
    this.queryStamp = new Int32Array(n)
    this.touchStamp = new Int32Array(n)
    this.touchSlot = new Int32Array(n)
    this.dirtyStamp = new Uint8Array(n)
    this.ringStamp = new Int32Array(n)

    // One normal rule everywhere (area-weighted face normals), so undo
    // restores normals exactly along with positions.
    this.normals = new Float32Array(3 * n)
    for (let v = 0; v < n; v++) this.computeNormal(v)
    for (let v = 0; v < n; v++) this.markDirty(v)

    this.setMatrix(options.matrixWorld ?? identity())
    this.rebuildGrid(this.meanEdgeLength() * 4 || 1)
  }

  /** Update the world matrix (column-major, 16 numbers). */
  setMatrix(matrixWorld: ArrayLike<number>) {
    this.matrix = Float64Array.from(matrixWorld)
    this.inverse = invertAffine(this.matrix)
    this.worldEdge = -1
    this.updateCentre()
  }

  setCentreMode(mode: CentreMode) {
    this.centreMode = mode
    this.updateCentre()
  }

  /** Radial centre in world space. */
  getCentre(): [number, number, number] {
    return [this.centre[0], this.centre[1], this.centre[2]]
  }

  /** World-space position of welded vertex v. */
  worldPosition(v: number, out: Float64Array | number[] = new Float64Array(3)) {
    const e = this.matrix, p = this.positions
    const x = p[3 * v], y = p[3 * v + 1], z = p[3 * v + 2]
    out[0] = e[0] * x + e[4] * y + e[8] * z + e[12]
    out[1] = e[1] * x + e[5] * y + e[9] * z + e[13]
    out[2] = e[2] * x + e[6] * y + e[10] * z + e[14]
    return out
  }

  /** Unit world-space normal of welded vertex v. */
  worldNormal(v: number, out: Float64Array | number[] = new Float64Array(3)) {
    // Normals transform by the inverse transpose of the linear part.
    const i = this.inverse, nrm = this.normals
    const x = nrm[3 * v], y = nrm[3 * v + 1], z = nrm[3 * v + 2]
    const wx = i[0] * x + i[1] * y + i[2] * z
    const wy = i[4] * x + i[5] * y + i[6] * z
    const wz = i[8] * x + i[9] * y + i[10] * z
    const len = Math.hypot(wx, wy, wz) || 1
    out[0] = wx / len
    out[1] = wy / len
    out[2] = wz / len
    return out
  }

  /** World-space bounding-box diagonal. */
  worldDiagonal(): number {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
    const w = new Float64Array(3)
    for (let v = 0; v < this.vertexCount; v++) {
      this.worldPosition(v, w)
      for (let a = 0; a < 3; a++) {
        if (w[a] < lo[a]) lo[a] = w[a]
        if (w[a] > hi[a]) hi[a] = w[a]
      }
    }
    return Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
  }

  /** Local-space half extents of a world-space sphere of the given radius. */
  localRadiusExtents(radius: number): [number, number, number] {
    const h = this.localHalfExtents()
    return [radius * h[0], radius * h[1], radius * h[2]]
  }

  get isStroking() {
    return this.stroking
  }

  beginStroke() {
    this.strokeId++
    this.stroking = true
    this.touchedCount = 0
  }

  /**
   * Apply one brush dab centred on a world-space point. Returns the number of
   * vertices moved. A dab outside a stroke starts and ends its own stroke.
   */
  dab(centre: ArrayLike<number>, settings: DabSettings): number {
    const radius = settings.radius
    const strength = Math.min(1, Math.max(0, settings.strength))
    if (!(radius > 0) || strength === 0) return 0
    const own = !this.stroking
    if (own) this.beginStroke()
    this.ensureCellSize(radius)
    let count: number
    if (settings.brush === 'smooth') {
      count = this.smooth(centre, radius, strength, settings.falloff)
    } else {
      // Draw-style brushes push along one direction for the whole dab.
      const area = settings.brush === 'expand' || settings.brush === 'contract'
        ? this.areaNormal(centre, radius, settings.view)
        : null
      count = this.select(centre, radius, settings.falloff)
      if (count > 0) this.displace(count, settings.brush, radius, strength, area)
    }
    if (count > 0) this.updateNormalsAround(count)
    if (own) this.endStroke()
    return count
  }

  /** Finish the stroke and return its undo record, or null if nothing moved. */
  endStroke(): StrokeRecord | null {
    if (!this.stroking) return null
    this.stroking = false
    const k = this.touchedCount
    if (k === 0) return null
    const indices = this.touched.slice(0, k)
    const before = this.touchedBefore.slice(0, 3 * k)
    const after = new Float32Array(3 * k)
    for (let s = 0; s < k; s++) {
      const v = indices[s]
      after[3 * s] = this.positions[3 * v]
      after[3 * s + 1] = this.positions[3 * v + 1]
      after[3 * s + 2] = this.positions[3 * v + 2]
    }
    if (this.slack > this.cellSize * 0.5) this.rebuildGrid(this.cellSize)
    return { indices, before, after }
  }

  /** Put a stroke's positions back ('before' undoes it, 'after' redoes it). */
  applyRecord(record: StrokeRecord, which: 'before' | 'after') {
    const values = which === 'before' ? record.before : record.after
    this.setPositions(record.indices, values)
  }

  /** Restore every vertex to its position when the session began. */
  reset() {
    const changed: number[] = []
    for (let v = 0; v < this.vertexCount; v++) {
      const p = this.positions, o = this.original
      if (p[3 * v] !== o[3 * v] || p[3 * v + 1] !== o[3 * v + 1] || p[3 * v + 2] !== o[3 * v + 2]) changed.push(v)
    }
    const indices = Int32Array.from(changed)
    const values = new Float32Array(3 * indices.length)
    indices.forEach((v, s) => values.set(this.original.subarray(3 * v, 3 * v + 3), 3 * s))
    this.setPositions(indices, values)
    return indices.length
  }

  /** True if any vertex differs from the session start. */
  isModified(): boolean {
    for (let k = 0; k < this.positions.length; k++) if (this.positions[k] !== this.original[k]) return true
    return false
  }

  /**
   * Copy changed welded vertices to the geometry's arrays. Returns the range of
   * geometry vertices written (inclusive), or null if nothing changed.
   */
  sync(): { start: number; end: number } | null {
    if (this.dirtyCount === 0) return null
    let start = Infinity, end = -1
    const gp = this.geometryPositions, gn = this.geometryNormals
    for (let d = 0; d < this.dirtyCount; d++) {
      const v = this.dirty[d]
      this.dirtyStamp[v] = 0
      const x = this.positions[3 * v], y = this.positions[3 * v + 1], z = this.positions[3 * v + 2]
      const nx = this.normals[3 * v], ny = this.normals[3 * v + 1], nz = this.normals[3 * v + 2]
      for (let k = this.groupStart[v]; k < this.groupStart[v + 1]; k++) {
        const g = this.groupItems[k]
        gp[3 * g] = x; gp[3 * g + 1] = y; gp[3 * g + 2] = z
        if (gn) {
          gn[3 * g] = nx; gn[3 * g + 1] = ny; gn[3 * g + 2] = nz
        }
        if (g < start) start = g
        if (g > end) end = g
      }
    }
    this.dirtyCount = 0
    return { start, end }
  }

  /** Mean neighbour offset |p - mean(neighbours)| over vertices (local units). */
  roughness(vertices: ArrayLike<number>): number {
    let total = 0
    for (let s = 0; s < vertices.length; s++) {
      const v = vertices[s]
      const a = this.nbStart[v], b = this.nbStart[v + 1]
      if (b === a) continue
      let mx = 0, my = 0, mz = 0
      for (let k = a; k < b; k++) {
        const u = this.nbItems[k]
        mx += this.positions[3 * u]; my += this.positions[3 * u + 1]; mz += this.positions[3 * u + 2]
      }
      const inv = 1 / (b - a)
      total += Math.hypot(
        this.positions[3 * v] - mx * inv, this.positions[3 * v + 1] - my * inv, this.positions[3 * v + 2] - mz * inv,
      )
    }
    return total / Math.max(vertices.length, 1)
  }

  /** Falloff-weighted mean world normal of the vertices within a world sphere, or null. */
  areaNormal(centre: ArrayLike<number>, radius: number, view?: ArrayLike<number>): [number, number, number] | null {
    this.ensureCellSize(radius)
    // Blender's area normal: the normals near the brush centre, front-facing
    // ones only when there are any.
    let count = this.select(centre, radius * AREA_NORMAL_RADIUS, 'smooth')
    if (count === 0) count = this.select(centre, radius, 'smooth')
    if (count === 0) return null
    const n = new Float64Array(3)
    const front = [0, 0, 0], back = [0, 0, 0]
    for (let s = 0; s < count; s++) {
      this.worldNormal(this.hits[s], n)
      const w = this.weights[s]
      const sum = view && n[0] * view[0] + n[1] * view[1] + n[2] * view[2] > 0 ? back : front
      sum[0] += n[0] * w; sum[1] += n[1] * w; sum[2] += n[2] * w
    }
    const use = Math.hypot(front[0], front[1], front[2]) > 0 ? front : back
    const len = Math.hypot(use[0], use[1], use[2])
    return len > 0 ? [use[0] / len, use[1] / len, use[2] / len] : null
  }


  /** Vertices within a world-space sphere (for tests and diagnostics). */
  verticesWithin(centre: ArrayLike<number>, radius: number): Int32Array {
    this.ensureCellSize(radius)
    const count = this.select(centre, radius, 'linear', true)
    return this.hits.slice(0, count)
  }

  // --- internals ---

  private updateCentre() {
    if (this.centreMode === 'origin') {
      this.centre[0] = this.matrix[12]
      this.centre[1] = this.matrix[13]
      this.centre[2] = this.matrix[14]
      return
    }
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
    const w = new Float64Array(3)
    const e = this.matrix, p = this.original
    for (let v = 0; v < this.vertexCount; v++) {
      const x = p[3 * v], y = p[3 * v + 1], z = p[3 * v + 2]
      w[0] = e[0] * x + e[4] * y + e[8] * z + e[12]
      w[1] = e[1] * x + e[5] * y + e[9] * z + e[13]
      w[2] = e[2] * x + e[6] * y + e[10] * z + e[14]
      for (let a = 0; a < 3; a++) {
        if (w[a] < lo[a]) lo[a] = w[a]
        if (w[a] > hi[a]) hi[a] = w[a]
      }
    }
    // The bounding box of the session's starting shape, so the centre does not
    // drift as the user sculpts.
    for (let a = 0; a < 3; a++) this.centre[a] = (lo[a] + hi[a]) / 2
  }

  private meanEdgeLength(): number {
    let total = 0, count = 0
    const f = this.faces, p = this.positions
    const step = Math.max(1, Math.floor(f.length / 3 / 20000))
    for (let t = 0; t < f.length / 3; t += step) {
      const a = f[3 * t], b = f[3 * t + 1]
      total += Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2])
      count++
    }
    return count ? total / count : 0
  }

  /** Mean world-space edge length of the starting shape, from a sample of faces. */
  private meanWorldEdgeLength(): number {
    let total = 0, count = 0
    const f = this.faces, p = this.original, e = this.matrix
    const step = Math.max(1, Math.floor(f.length / 3 / 20000))
    for (let t = 0; t < f.length / 3; t += step) {
      const a = 3 * f[3 * t], b = 3 * f[3 * t + 1]
      const x = p[a] - p[b], y = p[a + 1] - p[b + 1], z = p[a + 2] - p[b + 2]
      total += Math.hypot(e[0] * x + e[4] * y + e[8] * z, e[1] * x + e[5] * y + e[9] * z, e[2] * x + e[6] * y + e[10] * z)
      count++
    }
    return count ? total / count : 0
  }

  /** Local half-extent of a world-space sphere of radius 1, per axis. */
  private localHalfExtents(): [number, number, number] {
    const i = this.inverse
    return [
      Math.hypot(i[0], i[4], i[8]),
      Math.hypot(i[1], i[5], i[9]),
      Math.hypot(i[2], i[6], i[10]),
    ]
  }

  private ensureCellSize(radius: number) {
    const h = this.localHalfExtents()
    const desired = (radius * Math.max(h[0], h[1], h[2])) / 2
    if (!(desired > 0)) return
    if (this.cellSize < desired * 0.5 || this.cellSize > desired * 2) this.rebuildGrid(desired)
  }

  private rebuildGrid(cellSize: number) {
    const n = this.vertexCount
    this.gridPositions.set(this.positions)
    this.slack = 0
    this.cellSize = cellSize
    let size = 1
    while (size < n * 2) size <<= 1
    this.tableMask = size - 1
    const lo = [Infinity, Infinity, Infinity]
    for (let v = 0; v < n; v++) {
      for (let a = 0; a < 3; a++) if (this.positions[3 * v + a] < lo[a]) lo[a] = this.positions[3 * v + a]
    }
    this.gridOrigin = Float64Array.from(lo.map((value) => (Number.isFinite(value) ? value : 0)))
    const keys = new Int32Array(n)
    const counts = new Int32Array(size)
    const inv = 1 / cellSize
    for (let v = 0; v < n; v++) {
      const cx = Math.floor((this.positions[3 * v] - this.gridOrigin[0]) * inv)
      const cy = Math.floor((this.positions[3 * v + 1] - this.gridOrigin[1]) * inv)
      const cz = Math.floor((this.positions[3 * v + 2] - this.gridOrigin[2]) * inv)
      const key = hashCell(cx, cy, cz, this.tableMask)
      keys[v] = key
      counts[key]++
    }
    this.cellStart = csrFromCounts(counts)
    this.cellItems = new Int32Array(n)
    const fill = this.cellStart.slice(0, size)
    for (let v = 0; v < n; v++) this.cellItems[fill[keys[v]]++] = v
  }

  /** Fill hits/weights with vertices inside the world sphere; return the count. */
  private select(centre: ArrayLike<number>, radius: number, falloff: Falloff, includeEdge = false): number {
    const e = this.matrix, i = this.inverse
    const cwx = centre[0], cwy = centre[1], cwz = centre[2]
    const clx = i[0] * cwx + i[4] * cwy + i[8] * cwz + i[12]
    const cly = i[1] * cwx + i[5] * cwy + i[9] * cwz + i[13]
    const clz = i[2] * cwx + i[6] * cwy + i[10] * cwz + i[14]
    const h = this.localHalfExtents()
    const pad = this.slack
    const hx = radius * h[0] + pad, hy = radius * h[1] + pad, hz = radius * h[2] + pad
    const inv = 1 / this.cellSize
    const o = this.gridOrigin
    const x0 = Math.floor((clx - hx - o[0]) * inv), x1 = Math.floor((clx + hx - o[0]) * inv)
    const y0 = Math.floor((cly - hy - o[1]) * inv), y1 = Math.floor((cly + hy - o[1]) * inv)
    const z0 = Math.floor((clz - hz - o[2]) * inv), z1 = Math.floor((clz + hz - o[2]) * inv)
    const cells = (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1)
    const r2 = radius * radius
    const p = this.positions
    let count = 0
    const consider = (v: number) => {
      const x = p[3 * v], y = p[3 * v + 1], z = p[3 * v + 2]
      const dx = e[0] * x + e[4] * y + e[8] * z + e[12] - cwx
      const dy = e[1] * x + e[5] * y + e[9] * z + e[13] - cwy
      const dz = e[2] * x + e[6] * y + e[10] * z + e[14] - cwz
      const d2 = dx * dx + dy * dy + dz * dz
      if (d2 >= r2) return
      const w = includeEdge ? 1 : falloffWeight(falloff, Math.sqrt(d2) / radius)
      if (w <= 0) return
      if (count >= this.hits.length) {
        this.hits = growInt(this.hits, count + 1)
        this.weights = growFloat(this.weights, this.hits.length)
      }
      this.hits[count] = v
      this.weights[count] = w
      count++
    }
    if (!(cells > 0) || cells > MAX_QUERY_CELLS) {
      for (let v = 0; v < this.vertexCount; v++) consider(v)
      return count
    }
    const tick = ++this.queryTick
    for (let cx = x0; cx <= x1; cx++) {
      for (let cy = y0; cy <= y1; cy++) {
        for (let cz = z0; cz <= z1; cz++) {
          const key = hashCell(cx, cy, cz, this.tableMask)
          for (let k = this.cellStart[key]; k < this.cellStart[key + 1]; k++) {
            const v = this.cellItems[k]
            // Hash collisions can list a vertex under several cells in range.
            if (this.queryStamp[v] === tick) continue
            this.queryStamp[v] = tick
            consider(v)
          }
        }
      }
    }
    return count
  }

  /** Record v's position before its first move in this stroke. */
  private touch(v: number) {
    if (this.touchStamp[v] === this.strokeId) return
    this.touchStamp[v] = this.strokeId
    const slot = this.touchedCount++
    this.touched = growInt(this.touched, this.touchedCount)
    this.touchedBefore = growFloat(this.touchedBefore, 3 * this.touchedCount)
    this.touchSlot[v] = slot
    this.touched[slot] = v
    this.touchedBefore[3 * slot] = this.positions[3 * v]
    this.touchedBefore[3 * slot + 1] = this.positions[3 * v + 1]
    this.touchedBefore[3 * slot + 2] = this.positions[3 * v + 2]
  }

  /** Position at the start of this stroke (stable reference for Normalize). */
  private strokeStartWorld(v: number, out: Float64Array) {
    const p = this.touchStamp[v] === this.strokeId ? this.touchedBefore : this.positions
    const base = this.touchStamp[v] === this.strokeId ? 3 * this.touchSlot[v] : 3 * v
    const e = this.matrix
    const x = p[base], y = p[base + 1], z = p[base + 2]
    out[0] = e[0] * x + e[4] * y + e[8] * z + e[12]
    out[1] = e[1] * x + e[5] * y + e[9] * z + e[13]
    out[2] = e[2] * x + e[6] * y + e[10] * z + e[14]
  }

  /** Move vertex v to a world-space position, clamped and checked. */
  private moveTo(v: number, wx: number, wy: number, wz: number, maxMove: number) {
    const cur = this.worldPosition(v, this.current)
    let dx = wx - cur[0], dy = wy - cur[1], dz = wz - cur[2]
    const len = Math.hypot(dx, dy, dz)
    if (!Number.isFinite(len) || len === 0) return
    if (len > maxMove) {
      const s = maxMove / len
      dx *= s; dy *= s; dz *= s
    }
    const i = this.inverse
    const x = cur[0] + dx, y = cur[1] + dy, z = cur[2] + dz
    const lx = i[0] * x + i[4] * y + i[8] * z + i[12]
    const ly = i[1] * x + i[5] * y + i[9] * z + i[13]
    const lz = i[2] * x + i[6] * y + i[10] * z + i[14]
    if (!Number.isFinite(lx) || !Number.isFinite(ly) || !Number.isFinite(lz)) return
    this.touch(v)
    this.positions[3 * v] = lx
    this.positions[3 * v + 1] = ly
    this.positions[3 * v + 2] = lz
    const g = this.gridPositions
    const drift = Math.hypot(lx - g[3 * v], ly - g[3 * v + 1], lz - g[3 * v + 2])
    if (drift > this.slack) this.slack = drift
  }

  private displace(count: number, brush: BrushKind, radius: number, strength: number, area: number[] | null) {
    const maxMove = radius * MAX_DAB_SHARE
    const c = this.centre
    const w = new Float64Array(3)
    const nrm = new Float64Array(3)
    let meanRadius = 0
    if (brush === 'normalize') {
      // Falloff-weighted mean distance from the centre, from the stroke's
      // starting positions so the target does not drift within a stroke.
      let total = 0, weight = 0
      for (let s = 0; s < count; s++) {
        this.strokeStartWorld(this.hits[s], w)
        total += this.weights[s] * Math.hypot(w[0] - c[0], w[1] - c[1], w[2] - c[2])
        weight += this.weights[s]
      }
      meanRadius = weight > 0 ? total / weight : 0
    }
    // Compute every target first, then move, so the order of vertices does not matter.
    this.scratch = this.scratch.length >= 3 * count ? this.scratch : new Float64Array(3 * count * 2)
    const target = this.scratch
    for (let s = 0; s < count; s++) {
      const v = this.hits[s]
      const weight = this.weights[s]
      this.worldPosition(v, w)
      let tx = w[0], ty = w[1], tz = w[2]
      if (brush === 'expand' || brush === 'contract') {
        // Blender's Draw brush: every vertex moves along the area normal.
        if (area) {
          const amount = (brush === 'expand' ? 1 : -1) * MOVE_RATE * radius * strength * weight
          tx += area[0] * amount; ty += area[1] * amount; tz += area[2] * amount
        }
      } else if (brush === 'thicken' || brush === 'thin') {
        this.worldNormal(v, nrm)
        const amount = (brush === 'thicken' ? 1 : -1) * MOVE_RATE * radius * strength * weight
        tx += nrm[0] * amount; ty += nrm[1] * amount; tz += nrm[2] * amount
      } else {
        const rx = w[0] - c[0], ry = w[1] - c[1], rz = w[2] - c[2]
        const r = Math.hypot(rx, ry, rz)
        if (r > 1e-12) {
          const amount = (meanRadius - r) * Math.min(1, NORMALIZE_RATE * strength * weight)
          tx += (rx / r) * amount; ty += (ry / r) * amount; tz += (rz / r) * amount
        }
      }
      target[3 * s] = tx; target[3 * s + 1] = ty; target[3 * s + 2] = tz
    }
    for (let s = 0; s < count; s++) {
      this.moveTo(this.hits[s], target[3 * s], target[3 * s + 1], target[3 * s + 2], maxMove)
    }
  }

  /**
   * Smoothing at the brush's own scale. Each vertex is compared with a
   * weighted average of the surface within a kernel of half the brush radius
   * and moved along its normal to remove the difference. That difference,
   * averaged over a kernel twice as wide, is subtracted first (a difference of
   * Gaussians), so evenly curved surfaces keep their shape while bumps, ridges
   * and steps narrower than the brush are flattened. Where the kernel also
   * holds surface facing the other way (a fold or fin, as region merges can
   * leave), the vertex is pulled to the plain 3D average instead, which
   * collapses and retracts the fold. A tangential 1-ring relaxation keeps the
   * triangles even. Kernel averages use a subsample of the surface sized to
   * the kernel, so the cost per vertex does not grow with mesh density.
   * Leaves the moved vertices in hits[0..count) for the normal update and
   * returns count.
   */
  private smooth(centre: ArrayLike<number>, radius: number, strength: number, falloff: Falloff): number {
    if (!(this.worldEdge >= 0)) this.worldEdge = this.meanWorldEdgeLength()
    const kernel = Math.max(SMOOTH_KERNEL_SHARE * radius, SMOOTH_KERNEL_EDGES * this.worldEdge)
    const wide = kernel * SMOOTH_BASE_SCALE
    // Hits need wide averages of offsets, and each offset needs a kernel around it.
    const reach = radius + wide + kernel
    const poolCount = this.select(centre, reach, falloff, true)
    if (poolCount === 0) return 0
    const pool = this.hits.slice(0, poolCount)
    // Pool entries are spread over a ball of radius reach; a kernel of radius k
    // covers about (k / reach)^2 of them on a surface. Samples are chosen by
    // vertex index, so the choice does not depend on grid order or transform.
    const strideFor = (k: number) => Math.max(1, Math.floor((poolCount * (k / reach) ** 2) / SMOOTH_SAMPLES))
    const fineStride = strideFor(kernel), coarseStride = strideFor(wide)
    const pos = new Float64Array(3 * poolCount)
    const nrm = new Float64Array(3 * poolCount)
    const weight = new Float32Array(poolCount)
    const used = new Uint8Array(poolCount)
    const w = new Float64Array(3)
    const r2 = radius * radius
    const near2 = (radius + wide) ** 2
    const e = this.matrix, p = this.positions
    let hitCount = 0
    for (let s = 0; s < poolCount; s++) {
      const v = pool[s]
      const x = p[3 * v], y = p[3 * v + 1], z = p[3 * v + 2]
      const wx = e[0] * x + e[4] * y + e[8] * z + e[12]
      const wy = e[1] * x + e[5] * y + e[9] * z + e[13]
      const wz = e[2] * x + e[6] * y + e[10] * z + e[14]
      const dx = wx - centre[0], dy = wy - centre[1], dz = wz - centre[2]
      const d2 = dx * dx + dy * dy + dz * dz
      let flags = v % fineStride === 0 ? 1 : 0
      if (d2 < near2 && v % coarseStride === 0) flags |= 2
      if (d2 < r2) {
        weight[s] = falloffWeight(falloff, Math.sqrt(d2) / radius)
        if (weight[s] > 0) { hitCount++; flags |= 4 }
      }
      used[s] = flags
      if (!flags) continue
      pos[3 * s] = wx; pos[3 * s + 1] = wy; pos[3 * s + 2] = wz
      this.worldNormal(v, w)
      nrm.set(w, 3 * s)
    }
    if (hitCount === 0) return 0

    const fine = this.sampleGrid(pos, kernel, used, 1)
    const coarse = this.sampleGrid(pos, wide, used, 2)

    /** Kernel-weighted mean over a sample grid near pool entry s: of value[k], or of the normal offset when value is null. */
    const kernelMean = (s: number, grid: SampleGrid, value: Float64Array | null, fold: Float64Array | null = null): number => {
      const px = pos[3 * s], py = pos[3 * s + 1], pz = pos[3 * s + 2]
      const nx = nrm[3 * s], ny = nrm[3 * s + 1], nz = nrm[3 * s + 2]
      const size = grid.cell, inv = 1 / size
      const k2 = size * size
      const invK2 = 1 / k2
      const cx = Math.floor(px * inv), cy = Math.floor(py * inv), cz = Math.floor(pz * inv)
      const tick = ++grid.tick
      let total = 0, sum = 0
      let all = 0, opposite = 0, fx = 0, fy = 0, fz = 0
      for (let ix = cx - 1; ix <= cx + 1; ix++) {
        for (let iy = cy - 1; iy <= cy + 1; iy++) {
          for (let iz = cz - 1; iz <= cz + 1; iz++) {
            const key = hashCell(ix, iy, iz, grid.mask)
            for (let c = grid.start[key]; c < grid.start[key + 1]; c++) {
              const k = grid.items[c]
              if (grid.stamp[k] === tick) continue
              grid.stamp[k] = tick
              const u = grid.samples[k]
              const dx = pos[3 * u] - px, dy = pos[3 * u + 1] - py, dz = pos[3 * u + 2] - pz
              const d2 = dx * dx + dy * dy + dz * dz
              if (d2 >= k2) continue
              // Smooth compact weight, zero at the kernel edge, so a sample
              // entering or leaving the kernel does not make the average jump.
              const q = 1 - d2 * invK2
              const facing = nx * nrm[3 * u] + ny * nrm[3 * u + 1] + nz * nrm[3 * u + 2]
              if (fold) {
                const h = q * q
                all += h
                if (facing < 0) opposite += h
                fx += h * dx; fy += h * dy; fz += h * dz
              }
              // Facing samples only, so the kernel does not reach through thin parts.
              if (facing <= 0) continue
              const g = q * q * facing
              total += g
              sum += g * (value ? value[k] : nx * dx + ny * dy + nz * dz)
            }
          }
        }
      }
      if (fold) {
        fold[0] = all > 0 ? fx / all : 0
        fold[1] = all > 0 ? fy / all : 0
        fold[2] = all > 0 ? fz / all : 0
        fold[3] = all > 0 ? opposite / all : 0
      }
      return total > 0 ? sum / total : 0
    }

    // Offset from the blurred surface at each coarse sample, for the compensation.
    const coarseOffset = new Float64Array(coarse.samples.length)
    for (let k = 0; k < coarse.samples.length; k++) coarseOffset[k] = kernelMean(coarse.samples[k], fine, null)

    this.scratch = this.scratch.length >= 3 * hitCount ? this.scratch : new Float64Array(3 * hitCount * 2)
    const target = this.scratch
    const moved = new Int32Array(hitCount)
    const maxMove = radius * MAX_DAB_SHARE
    const ring = new Float64Array(3)
    const fold = new Float64Array(4)
    let count = 0
    for (let s = 0; s < poolCount; s++) {
      if (!(weight[s] > 0)) continue
      const v = pool[s]
      const offset = kernelMean(s, fine, null, fold) - kernelMean(s, coarse, coarseOffset)
      const t = Math.min(1, SMOOTH_RATE * strength * weight[s])
      const px = pos[3 * s], py = pos[3 * s + 1], pz = pos[3 * s + 2]
      const nx = nrm[3 * s], ny = nrm[3 * s + 1], nz = nrm[3 * s + 2]
      let dx = offset * nx, dy = offset * ny, dz = offset * nz
      const a = this.nbStart[v], b = this.nbStart[v + 1]
      if (b > a) {
        let mx = 0, my = 0, mz = 0
        for (let k = a; k < b; k++) {
          this.worldPosition(this.nbItems[k], ring)
          mx += ring[0]; my += ring[1]; mz += ring[2]
        }
        const q = 1 / (b - a)
        let rx = mx * q - px, ry = my * q - py, rz = mz * q - pz
        const along = rx * nx + ry * ny + rz * nz
        rx -= along * nx; ry -= along * ny; rz -= along * nz
        dx += SMOOTH_RELAX * rx; dy += SMOOTH_RELAX * ry; dz += SMOOTH_RELAX * rz
      }
      // Where the kernel also holds surface facing the other way (a fold,
      // fin or flap), pull toward the plain 3D average instead, which
      // collapses the fold and retracts it.
      const f = foldShare(fold[3])
      dx += f * (fold[0] - dx); dy += f * (fold[1] - dy); dz += f * (fold[2] - dz)
      const tx = px + t * dx, ty = py + t * dy, tz = pz + t * dz
      moved[count] = v
      target[3 * count] = tx; target[3 * count + 1] = ty; target[3 * count + 2] = tz
      count++
    }
    for (let s = 0; s < count; s++) this.moveTo(moved[s], target[3 * s], target[3 * s + 1], target[3 * s + 2], maxMove)
    if (count > this.hits.length) {
      this.hits = growInt(this.hits, count)
      this.weights = growFloat(this.weights, this.hits.length)
    }
    this.hits.set(moved.subarray(0, count))
    return count
  }

  /**
   * Bucket the pool entries whose used flags include bit into a world-space
   * hash grid with cells the size of the kernel, so a kernel query visits
   * only the 27 cells around a point.
   */
  private sampleGrid(pos: Float64Array, cell: number, used: Uint8Array, bit: number): SampleGrid {
    const chosen: number[] = []
    for (let s = 0; s < used.length; s++) if (used[s] & bit) chosen.push(s)
    const samples = Int32Array.from(chosen)
    let size = 1
    while (size < samples.length * 2) size <<= 1
    const mask = size - 1
    const inv = 1 / cell
    const keys = new Int32Array(samples.length)
    const counts = new Int32Array(size)
    for (let k = 0; k < samples.length; k++) {
      const s = samples[k]
      keys[k] = hashCell(Math.floor(pos[3 * s] * inv), Math.floor(pos[3 * s + 1] * inv), Math.floor(pos[3 * s + 2] * inv), mask)
      counts[keys[k]]++
    }
    const start = csrFromCounts(counts)
    const items = new Int32Array(samples.length)
    const fill = start.slice(0, size)
    for (let k = 0; k < samples.length; k++) items[fill[keys[k]]++] = k
    return { samples, cell, mask, start, items, stamp: new Int32Array(samples.length), tick: 0 }
  }

  private markDirty(v: number) {
    if (this.dirtyStamp[v]) return
    this.dirtyStamp[v] = 1
    this.dirty = growInt(this.dirty, this.dirtyCount + 1)
    this.dirty[this.dirtyCount++] = v
  }

  private computeNormal(v: number) {
    const p = this.positions, f = this.faces
    let nx = 0, ny = 0, nz = 0
    for (let k = this.vfStart[v]; k < this.vfStart[v + 1]; k++) {
      const t = this.vfItems[k]
      const a = f[3 * t], b = f[3 * t + 1], c = f[3 * t + 2]
      const ax = p[3 * a], ay = p[3 * a + 1], az = p[3 * a + 2]
      const ux = p[3 * b] - ax, uy = p[3 * b + 1] - ay, uz = p[3 * b + 2] - az
      const wx = p[3 * c] - ax, wy = p[3 * c + 1] - ay, wz = p[3 * c + 2] - az
      // Cross product: length is twice the triangle area, so this is area-weighted.
      nx += uy * wz - uz * wy
      ny += uz * wx - ux * wz
      nz += ux * wy - uy * wx
    }
    const len = Math.hypot(nx, ny, nz)
    if (len > 0) {
      this.normals[3 * v] = nx / len
      this.normals[3 * v + 1] = ny / len
      this.normals[3 * v + 2] = nz / len
    }
  }

  /** Recompute normals of every vertex sharing a face with the given vertices. */
  private refreshNormals(vertices: ArrayLike<number>, count: number) {
    const tick = ++this.ringTick
    const ring: number[] = []
    for (let s = 0; s < count; s++) {
      const v = vertices[s]
      for (let k = this.vfStart[v]; k < this.vfStart[v + 1]; k++) {
        const t = this.vfItems[k]
        for (let c = 0; c < 3; c++) {
          const u = this.faces[3 * t + c]
          if (this.ringStamp[u] === tick) continue
          this.ringStamp[u] = tick
          ring.push(u)
        }
      }
      this.markDirty(v)
    }
    for (const u of ring) {
      this.computeNormal(u)
      this.markDirty(u)
    }
  }

  private updateNormalsAround(count: number) {
    this.refreshNormals(this.hits, count)
  }

  private setPositions(indices: Int32Array, values: Float32Array) {
    for (let s = 0; s < indices.length; s++) {
      const v = indices[s]
      this.positions[3 * v] = values[3 * s]
      this.positions[3 * v + 1] = values[3 * s + 1]
      this.positions[3 * v + 2] = values[3 * s + 2]
    }
    this.refreshNormals(indices, indices.length)
    if (indices.length) this.rebuildGrid(this.cellSize)
  }
}

/** Bytes held by a stroke record (indices plus before and after positions). */
export function recordBytes(record: StrokeRecord): number {
  return record.indices.byteLength + record.before.byteLength + record.after.byteLength
}
