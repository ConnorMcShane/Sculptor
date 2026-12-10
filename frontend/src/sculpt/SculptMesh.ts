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
/** Taubin smoothing factors per dab at full strength (shrink, then inflate). */
export const SMOOTH_LAMBDA = 0.5
export const SMOOTH_MU = -0.53
/** Taubin iterations per dab. */
export const SMOOTH_ITERATIONS = 3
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
    const count = this.select(centre, radius, settings.falloff)
    if (count > 0) {
      if (settings.brush === 'smooth') this.smooth(count, strength)
      else this.displace(count, settings.brush, radius, strength)
      this.updateNormalsAround(count)
    }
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
  areaNormal(centre: ArrayLike<number>, radius: number): [number, number, number] | null {
    this.ensureCellSize(radius)
    const count = this.select(centre, radius, 'smooth')
    if (count === 0) return null
    const n = new Float64Array(3)
    let x = 0, y = 0, z = 0
    for (let s = 0; s < count; s++) {
      this.worldNormal(this.hits[s], n)
      const w = this.weights[s]
      x += n[0] * w; y += n[1] * w; z += n[2] * w
    }
    const len = Math.hypot(x, y, z)
    return len > 0 ? [x / len, y / len, z / len] : null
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

  private displace(count: number, brush: BrushKind, radius: number, strength: number) {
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
      if (brush === 'thicken' || brush === 'thin') {
        this.worldNormal(v, nrm)
        const amount = (brush === 'thicken' ? 1 : -1) * MOVE_RATE * radius * strength * weight
        tx += nrm[0] * amount; ty += nrm[1] * amount; tz += nrm[2] * amount
      } else {
        const rx = w[0] - c[0], ry = w[1] - c[1], rz = w[2] - c[2]
        const r = Math.hypot(rx, ry, rz)
        if (r > 1e-12) {
          let amount: number
          if (brush === 'expand') amount = MOVE_RATE * radius * strength * weight
          else if (brush === 'contract') amount = -Math.min(MOVE_RATE * radius * strength * weight, r)
          else amount = (meanRadius - r) * Math.min(1, NORMALIZE_RATE * strength * weight)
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
   * Taubin smoothing over the brush region: a shrinking Laplacian step, then an
   * inflating one. Neighbour averaging commutes with affine transforms, so it
   * runs in local space and gives the same world result.
   */
  private smooth(count: number, strength: number) {
    this.scratch = this.scratch.length >= 3 * count ? this.scratch : new Float64Array(3 * count * 2)
    const next = this.scratch
    const factors: number[] = []
    for (let k = 0; k < SMOOTH_ITERATIONS; k++) factors.push(SMOOTH_LAMBDA, SMOOTH_MU)
    for (const factor of factors) {
      for (let s = 0; s < count; s++) {
        const v = this.hits[s]
        const a = this.nbStart[v], b = this.nbStart[v + 1]
        const px = this.positions[3 * v], py = this.positions[3 * v + 1], pz = this.positions[3 * v + 2]
        if (b === a) {
          next[3 * s] = px; next[3 * s + 1] = py; next[3 * s + 2] = pz
          continue
        }
        let mx = 0, my = 0, mz = 0
        for (let k = a; k < b; k++) {
          const u = this.nbItems[k]
          mx += this.positions[3 * u]; my += this.positions[3 * u + 1]; mz += this.positions[3 * u + 2]
        }
        const inv = 1 / (b - a)
        const t = factor * Math.min(1, strength * this.weights[s])
        next[3 * s] = px + t * (mx * inv - px)
        next[3 * s + 1] = py + t * (my * inv - py)
        next[3 * s + 2] = pz + t * (mz * inv - pz)
      }
      for (let s = 0; s < count; s++) {
        const v = this.hits[s]
        const x = next[3 * s], y = next[3 * s + 1], z = next[3 * s + 2]
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue
        if (x === this.positions[3 * v] && y === this.positions[3 * v + 1] && z === this.positions[3 * v + 2]) continue
        this.touch(v)
        this.positions[3 * v] = x
        this.positions[3 * v + 1] = y
        this.positions[3 * v + 2] = z
        const g = this.gridPositions
        const drift = Math.hypot(x - g[3 * v], y - g[3 * v + 1], z - g[3 * v + 2])
        if (drift > this.slack) this.slack = drift
      }
    }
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
