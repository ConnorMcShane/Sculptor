// @vitest-environment node
import { describe, expect, it } from 'vitest'
import { SculptHistory } from './history'
import { SculptMesh, falloffWeight } from './SculptMesh'
import type { BrushKind, DabSettings, Falloff } from './SculptMesh'
import { awkwardMatrix, bake, cylinder, finPlane, flatPlane, irregularSphere, lowPolyIrregular, seamSphere, uvSphere } from './testMeshes'
import type { TestMesh } from './testMeshes'

function make(mesh: TestMesh, matrix?: number[]) {
  return new SculptMesh(mesh.positions.slice(), mesh.index, {
    geometryNormals: mesh.normals.slice(),
    matrixWorld: matrix,
  })
}

const settings = (brush: BrushKind, extra: Partial<DabSettings> = {}): DabSettings => ({
  brush, radius: 0.4, strength: 1, falloff: 'smooth', ...extra,
})

function worldPositions(mesh: SculptMesh): Float64Array {
  const out = new Float64Array(mesh.vertexCount * 3)
  const w = new Float64Array(3)
  for (let v = 0; v < mesh.vertexCount; v++) {
    mesh.worldPosition(v, w)
    out.set(w, 3 * v)
  }
  return out
}

function radial(mesh: SculptMesh, positions: Float64Array, v: number) {
  const c = mesh.getCentre()
  return Math.hypot(positions[3 * v] - c[0], positions[3 * v + 1] - c[1], positions[3 * v + 2] - c[2])
}

function variance(values: number[]) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length
  return values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length
}

/** A surface point: the vertex nearest a world direction from the centre. */
function surfacePoint(mesh: SculptMesh, dir: [number, number, number]): [number, number, number] {
  const c = mesh.getCentre()
  const w = new Float64Array(3)
  let best = -Infinity
  let point: [number, number, number] = [0, 0, 0]
  const len = Math.hypot(...dir)
  for (let v = 0; v < mesh.vertexCount; v++) {
    mesh.worldPosition(v, w)
    const d = Math.hypot(w[0] - c[0], w[1] - c[1], w[2] - c[2]) || 1
    const score = ((w[0] - c[0]) * dir[0] + (w[1] - c[1]) * dir[1] + (w[2] - c[2]) * dir[2]) / (d * len)
    if (score > best) {
      best = score
      point = [w[0], w[1], w[2]]
    }
  }
  return point
}

const MESHES: [string, () => TestMesh][] = [
  ['UV sphere', () => uvSphere()],
  ['irregular sphere', () => irregularSphere(16)],
  ['cylinder', () => cylinder()],
  ['low-poly irregular', () => lowPolyIrregular()],
]

describe('falloff', () => {
  it('is 1 at the centre, 0 at the edge, and decreasing', () => {
    for (const falloff of ['smooth', 'linear', 'sharp'] as Falloff[]) {
      expect(falloffWeight(falloff, 0)).toBe(1)
      expect(falloffWeight(falloff, 1)).toBe(0)
      expect(falloffWeight(falloff, 1.5)).toBe(0)
      let previous = 1
      for (let t = 0.05; t < 1; t += 0.05) {
        const w = falloffWeight(falloff, t)
        expect(w).toBeLessThanOrEqual(previous)
        previous = w
      }
    }
    // At half radius: sharp < linear < smooth.
    expect(falloffWeight('sharp', 0.5)).toBeCloseTo(0.25)
    expect(falloffWeight('linear', 0.5)).toBeCloseTo(0.5)
    expect(falloffWeight('smooth', 0.5)).toBeCloseTo(0.5)
    expect(falloffWeight('smooth', 0.25)).toBeGreaterThan(falloffWeight('linear', 0.25))
  })
})

describe.each(MESHES)('brushes on a %s', (_name, build) => {
  const radius = (mesh: SculptMesh) => 0.25 * mesh.worldDiagonal()

  it('Expand moves along and Contract against the area normal, all in one direction', () => {
    for (const brush of ['expand', 'contract'] as BrushKind[]) {
      const mesh = make(build())
      const point = surfacePoint(mesh, [0.3, 0.2, 1])
      const r = radius(mesh)
      const area = mesh.areaNormal(point, r)!
      const affected = mesh.verticesWithin(point, r)
      const before = worldPositions(mesh)
      mesh.dab(point, settings(brush, { radius: r }))
      const after = worldPositions(mesh)
      let moved = 0
      for (const v of affected) {
        const d = [0, 1, 2].map((a) => after[3 * v + a] - before[3 * v + a])
        const len = Math.hypot(...d)
        // Positions are float32: tiny moves at the brush edge carry rounding.
        if (len < 1e-3 * r) continue
        moved++
        const along = (d[0] * area[0] + d[1] * area[1] + d[2] * area[2]) / len
        expect(along).toBeCloseTo(brush === 'expand' ? 1 : -1, 3)
      }
      expect(moved).toBeGreaterThan(0)
    }
  })

  it('Thicken moves along and Thin against the surface normal', () => {
    for (const brush of ['thicken', 'thin'] as BrushKind[]) {
      const mesh = make(build())
      const point = surfacePoint(mesh, [1, 0.4, 0.2])
      const r = radius(mesh)
      const affected = mesh.verticesWithin(point, r)
      const before = worldPositions(mesh)
      const normals = affected.map(() => 0)
      const nrm = Array.from(affected, (v) => Array.from(mesh.worldNormal(v)))
      mesh.dab(point, settings(brush, { radius: r }))
      const after = worldPositions(mesh)
      let moved = 0
      affected.forEach((v, s) => {
        const d = [0, 1, 2].map((a) => after[3 * v + a] - before[3 * v + a])
        const along = d[0] * nrm[s][0] + d[1] * nrm[s][1] + d[2] * nrm[s][2]
        if (Math.hypot(...d) === 0) return
        moved++
        normals[s] = along
        if (brush === 'thicken') expect(along).toBeGreaterThan(0)
        else expect(along).toBeLessThan(0)
      })
      expect(moved).toBeGreaterThan(0)
    }
  })

  it('leaves vertices outside the brush exactly unchanged', () => {
    for (const brush of ['expand', 'contract', 'thicken', 'thin', 'smooth', 'normalize'] as BrushKind[]) {
      const mesh = make(build())
      const point = surfacePoint(mesh, [0, 1, 0.5])
      const r = radius(mesh)
      const inside = new Set(mesh.verticesWithin(point, r))
      const before = mesh.positions.slice()
      mesh.dab(point, settings(brush, { radius: r }))
      for (let v = 0; v < mesh.vertexCount; v++) {
        if (inside.has(v)) continue
        expect([mesh.positions[3 * v], mesh.positions[3 * v + 1], mesh.positions[3 * v + 2]])
          .toEqual([before[3 * v], before[3 * v + 1], before[3 * v + 2]])
      }
    }
  })
})

describe('Smooth and Normalize', () => {
  it('Smooth reduces local roughness on an irregular sphere', () => {
    const mesh = make(irregularSphere(24))
    // Add fine high-frequency noise so there is roughness to remove.
    const point = surfacePoint(mesh, [0.2, 0.9, 0.3])
    const region = mesh.verticesWithin(point, 0.35)
    const roughBefore = mesh.roughness(region)
    for (let k = 0; k < 4; k++) mesh.dab(point, settings('smooth', { radius: 0.5 }))
    const roughAfter = mesh.roughness(region)
    expect(roughAfter).toBeLessThan(roughBefore * 0.8)
  })

  it('Smooth keeps the overall size (little shrinkage)', () => {
    const mesh = make(uvSphere(1, 64, 48))
    const point = surfacePoint(mesh, [0, 0, 1])
    const region = mesh.verticesWithin(point, 0.3)
    const before = worldPositions(mesh)
    for (let k = 0; k < 10; k++) mesh.dab(point, settings('smooth', { radius: 0.5 }))
    const after = worldPositions(mesh)
    const shrink = Array.from(region, (v) => radial(mesh, before, v) - radial(mesh, after, v))
    expect(Math.max(...shrink)).toBeLessThan(0.005)
  })

  it('Smooth blends a merge seam (ridge plus step) into the surface', () => {
    const mesh = make(seamSphere())
    // Deviation of the radius from a straight ramp across the seam, on the front.
    const seamDeviation = () => {
      const w = new Float64Array(3)
      const rows: [number, number][] = []
      for (let v = 0; v < mesh.vertexCount; v++) {
        mesh.worldPosition(v, w)
        if (w[2] < 0.97) continue
        const r = Math.hypot(w[0], w[1], w[2])
        rows.push([Math.asin(w[1] / r), r])
      }
      const mean = (at: number) => {
        const near = rows.filter(([lat]) => Math.abs(lat - at) < 0.01)
        return near.reduce((a, [, r]) => a + r, 0) / near.length
      }
      const lo = mean(-0.12), hi = mean(0.12)
      let worst = 0
      for (const [lat, r] of rows) {
        if (Math.abs(lat) > 0.1) continue
        worst = Math.max(worst, Math.abs(r - (lo + ((hi - lo) * (lat + 0.12)) / 0.24)))
      }
      return worst
    }
    const before = seamDeviation()
    for (let pass = 0; pass < 3; pass++) {
      mesh.beginStroke()
      for (let a = -0.25; a <= 0.25; a += 0.02) {
        mesh.dab([Math.sin(a), 0, Math.cos(a)], settings('smooth', { radius: 0.25, strength: 0.5 }))
      }
      mesh.endStroke()
    }
    expect(before).toBeGreaterThan(0.011)
    expect(seamDeviation()).toBeLessThan(before * 0.2)
  })

  it('Smooth retracts a thin fin (a fold with opposite-facing sides)', () => {
    const mesh = make(finPlane())
    const finHeight = () => {
      let top = 0
      const w = new Float64Array(3)
      for (let v = 0; v < mesh.vertexCount; v++) {
        mesh.worldPosition(v, w)
        if (Math.abs(w[0]) < 0.2) top = Math.max(top, w[2])
      }
      return top
    }
    const before = finHeight()
    for (let pass = 0; pass < 3; pass++) {
      mesh.beginStroke()
      for (let x = -0.4; x <= 0.4; x += 0.04) mesh.dab([x, 0, 0.1], settings('smooth', { radius: 0.3, strength: 0.5 }))
      mesh.endStroke()
    }
    expect(finHeight()).toBeLessThan(before * 0.5)
  })

  it('Contract on a flat surface pushes straight in, not towards the model centre', () => {
    const mesh = make(flatPlane())
    const point = [0.6, 0.4, 0]
    const affected = mesh.verticesWithin(point, 0.2)
    const before = worldPositions(mesh)
    mesh.dab(point, settings('contract', { radius: 0.2, view: [0, 0, -1] }))
    const after = worldPositions(mesh)
    let deepest = 0
    for (const v of affected) {
      expect(Math.abs(after[3 * v] - before[3 * v])).toBeLessThan(1e-7)
      expect(Math.abs(after[3 * v + 1] - before[3 * v + 1])).toBeLessThan(1e-7)
      deepest = Math.min(deepest, after[3 * v + 2] - before[3 * v + 2])
    }
    expect(deepest).toBeLessThan(0)
  })

  it('the push direction ignores the far side of a thin part', () => {
    // Two parallel sheets 0.02 apart, facing away from each other, as a thin
    // part would be. Viewed from +z, only the top sheet's normals count.
    const top = flatPlane(), bottom = flatPlane()
    const n = top.positions.length / 3
    const positions = new Float32Array(6 * n), normals = new Float32Array(6 * n)
    positions.set(top.positions)
    normals.set(top.normals)
    for (let v = 0; v < n; v++) {
      positions[3 * (n + v)] = bottom.positions[3 * v]
      positions[3 * (n + v) + 1] = bottom.positions[3 * v + 1]
      positions[3 * (n + v) + 2] = -0.02
      normals[3 * (n + v) + 2] = -1
    }
    const index = new Uint32Array(2 * top.index.length)
    index.set(top.index)
    for (let k = 0; k < top.index.length; k += 3) {
      // Reverse the winding so the bottom sheet faces down.
      index[top.index.length + k] = top.index[k] + n
      index[top.index.length + k + 1] = top.index[k + 2] + n
      index[top.index.length + k + 2] = top.index[k + 1] + n
    }
    const mesh = new SculptMesh(positions, index, { geometryNormals: normals })
    const area = mesh.areaNormal([0, 0, 0], 0.3, [0, 0, -1])!
    expect(area[2]).toBeCloseTo(1, 5)
  })

  it('Normalize reduces the variance of radial distance', () => {
    const mesh = make(irregularSphere(24))
    const point = surfacePoint(mesh, [0.3, 0.3, 1])
    const region = mesh.verticesWithin(point, 0.4)
    const before = worldPositions(mesh)
    mesh.beginStroke()
    for (let k = 0; k < 5; k++) mesh.dab(point, settings('normalize', { radius: 0.6 }))
    mesh.endStroke()
    const after = worldPositions(mesh)
    const varBefore = variance(Array.from(region, (v) => radial(mesh, before, v)))
    const varAfter = variance(Array.from(region, (v) => radial(mesh, after, v)))
    expect(varAfter).toBeLessThan(varBefore * 0.7)
  })

  it('Normalize moves vertices beyond the mean inwards and inside it outwards', () => {
    const mesh = make(irregularSphere(24))
    const point = surfacePoint(mesh, [0.3, 0.3, 1])
    const r = 0.6
    const region = mesh.verticesWithin(point, r)
    const before = worldPositions(mesh)
    mesh.dab(point, settings('normalize', { radius: r, falloff: 'linear' }))
    const after = worldPositions(mesh)
    const radii = Array.from(region, (v) => radial(mesh, before, v))
    const sorted = [...radii].sort((a, b) => a - b)
    const low = sorted[Math.floor(sorted.length * 0.1)], high = sorted[Math.floor(sorted.length * 0.9)]
    region.forEach((v, s) => {
      const delta = radial(mesh, after, v) - radii[s]
      if (radii[s] >= high) expect(delta).toBeLessThanOrEqual(0)
      if (radii[s] <= low) expect(delta).toBeGreaterThanOrEqual(0)
    })
  })

  it("Normalize's target stays fixed within a stroke", () => {
    // Many dabs in one stroke converge on the starting mean, not a drifting one.
    const mesh = make(irregularSphere(16))
    const point = surfacePoint(mesh, [0.3, 0.3, 1])
    const region = mesh.verticesWithin(point, 0.2)
    mesh.beginStroke()
    for (let k = 0; k < 60; k++) mesh.dab(point, settings('normalize', { radius: 0.6 }))
    mesh.endStroke()
    const after = worldPositions(mesh)
    const radii = Array.from(region, (v) => radial(mesh, after, v))
    expect(variance(radii)).toBeLessThan(1e-4)
  })
})

describe('brush controls', () => {
  it('strength scales displacement', () => {
    const results = [0.25, 0.5, 1].map((strength) => {
      const mesh = make(uvSphere())
      const point = surfacePoint(mesh, [0, 0, 1])
      const before = worldPositions(mesh)
      mesh.dab(point, settings('expand', { strength }))
      const after = worldPositions(mesh)
      let max = 0
      for (let k = 0; k < before.length; k++) max = Math.max(max, Math.abs(after[k] - before[k]))
      return max
    })
    expect(results[1] / results[0]).toBeCloseTo(2, 1)
    expect(results[2] / results[1]).toBeCloseTo(2, 1)
  })

  it('brush size changes the affected region', () => {
    const counts = [0.2, 0.4, 0.8].map((radius) => {
      const mesh = make(uvSphere())
      return mesh.dab(surfacePoint(mesh, [0, 0, 1]), settings('expand', { radius }))
    })
    expect(counts[0]).toBeLessThan(counts[1])
    expect(counts[1]).toBeLessThan(counts[2])
  })

  it('falloff shapes displacement from centre to edge', () => {
    const profile = (falloff: Falloff) => {
      const mesh = make(uvSphere(1, 96, 64))
      const point = surfacePoint(mesh, [0, 0, 1])
      const before = worldPositions(mesh)
      mesh.dab(point, settings('expand', { radius: 0.5, falloff }))
      const after = worldPositions(mesh)
      // Displacement of the vertex nearest half the radius, relative to the centre's.
      let centre = 0, half = 0, halfError = Infinity
      for (let v = 0; v < mesh.vertexCount; v++) {
        const d = Math.hypot(before[3 * v] - point[0], before[3 * v + 1] - point[1], before[3 * v + 2] - point[2])
        const move = radial(mesh, after, v) - radial(mesh, before, v)
        if (d < 1e-6) centre = move
        if (Math.abs(d - 0.25) < halfError) {
          halfError = Math.abs(d - 0.25)
          half = move
        }
      }
      return half / centre
    }
    const sharp = profile('sharp'), linear = profile('linear'), smooth = profile('smooth')
    expect(sharp).toBeLessThan(linear)
    expect(linear).toBeGreaterThan(0.4)
    expect(sharp).toBeLessThan(0.35)
    expect(smooth).toBeGreaterThan(0.35)
  })

  it('a continuous stroke moves every vertex along its path and is one record', () => {
    const mesh = make(uvSphere(1, 96, 64))
    const history = new SculptHistory()
    const before = worldPositions(mesh)
    mesh.beginStroke()
    const path: [number, number, number][] = []
    for (let k = 0; k <= 20; k++) {
      const a = -0.8 + (1.6 * k) / 20
      path.push([Math.sin(a), 0, Math.cos(a)])
    }
    for (const point of path) mesh.dab(point, settings('expand', { radius: 0.15 }))
    history.push(mesh, mesh.endStroke())
    expect(history.getState().strokes).toBe(1)
    const after = worldPositions(mesh)
    // Every vertex within 0.03 of the path's arc moved outwards.
    for (let v = 0; v < mesh.vertexCount; v++) {
      const x = before[3 * v], y = before[3 * v + 1], z = before[3 * v + 2]
      const a = Math.atan2(x, z)
      if (Math.abs(y) < 0.03 && Math.abs(a) < 0.75 && z > 0) {
        expect(radial(mesh, after, v)).toBeGreaterThan(radial(mesh, before, v))
      }
    }
  })
})

describe('undo, redo and reset', () => {
  it('restore exact positions in order', () => {
    const mesh = make(irregularSphere(16))
    const history = new SculptHistory()
    const snapshots = [mesh.positions.slice()]
    const brushes: BrushKind[] = ['expand', 'thin', 'smooth', 'normalize']
    brushes.forEach((brush, k) => {
      mesh.beginStroke()
      for (let d = 0; d < 5; d++) mesh.dab(surfacePoint(mesh, [k, 1, 0.5 + d * 0.1]), settings(brush))
      history.push(mesh, mesh.endStroke())
      snapshots.push(mesh.positions.slice())
    })
    for (let k = brushes.length - 1; k >= 0; k--) {
      history.undo()
      expect(mesh.positions).toEqual(snapshots[k])
    }
    expect(history.undo()).toBeNull()
    for (let k = 1; k <= brushes.length; k++) {
      history.redo()
      expect(mesh.positions).toEqual(snapshots[k])
    }
    expect(history.redo()).toBeNull()
  })

  it('restore normals exactly too', () => {
    const mesh = make(uvSphere())
    const history = new SculptHistory()
    const normals = mesh.normals.slice()
    history.push(mesh, (mesh.beginStroke(), mesh.dab([0, 0, 1], settings('thicken')), mesh.endStroke()))
    expect(mesh.normals).not.toEqual(normals)
    history.undo()
    expect(mesh.normals).toEqual(normals)
  })

  it('a new stroke clears redo', () => {
    const mesh = make(uvSphere())
    const history = new SculptHistory()
    history.push(mesh, (mesh.beginStroke(), mesh.dab([0, 0, 1], settings('expand')), mesh.endStroke()))
    history.undo()
    expect(history.getState().canRedo).toBe(true)
    history.push(mesh, (mesh.beginStroke(), mesh.dab([0, 0, 1], settings('contract')), mesh.endStroke()))
    expect(history.getState().canRedo).toBe(false)
  })

  it('reset restores the original mesh', () => {
    const mesh = make(cylinder())
    const original = mesh.positions.slice()
    for (const brush of ['expand', 'thicken', 'smooth'] as BrushKind[]) mesh.dab([0.5, 0, 0], settings(brush))
    expect(mesh.isModified()).toBe(true)
    mesh.reset()
    expect(mesh.positions).toEqual(original)
    expect(mesh.isModified()).toBe(false)
  })

  it('an empty stroke records nothing', () => {
    const mesh = make(uvSphere())
    mesh.beginStroke()
    mesh.dab([10, 10, 10], settings('expand'))
    expect(mesh.endStroke()).toBeNull()
  })
})

describe('transformed meshes and geometry sync', () => {
  it('a translated, rotated, non-uniformly scaled mesh matches the same mesh baked into world space', () => {
    const base = irregularSphere(16)
    const matrix = awkwardMatrix()
    for (const brush of ['expand', 'contract', 'smooth', 'normalize'] as BrushKind[]) {
      const transformed = make(base, matrix)
      const baked = make({ ...base, positions: bake(base.positions, matrix) })
      const point = surfacePoint(baked, [0.2, 1, 0.4])
      transformed.dab(point, settings(brush, { radius: 0.5 }))
      baked.dab(point, settings(brush, { radius: 0.5 }))
      const a = worldPositions(transformed), b = worldPositions(baked)
      let maxError = 0
      for (let k = 0; k < a.length; k++) maxError = Math.max(maxError, Math.abs(a[k] - b[k]))
      expect(maxError, brush).toBeLessThan(1e-4)
    }
  })

  it('selects by world distance and thickens along world normals on a transformed mesh', () => {
    const base = uvSphere()
    const matrix = awkwardMatrix()
    const mesh = make(base, matrix)
    const point = surfacePoint(mesh, [0, 1, 0])
    const affected = mesh.verticesWithin(point, 0.3)
    const w = new Float64Array(3)
    for (const v of affected) {
      mesh.worldPosition(v, w)
      expect(Math.hypot(w[0] - point[0], w[1] - point[1], w[2] - point[2])).toBeLessThan(0.3)
    }
    const before = worldPositions(mesh)
    const normals = Array.from(affected, (v) => Array.from(mesh.worldNormal(v)))
    mesh.dab(point, settings('thicken', { radius: 0.3 }))
    const after = worldPositions(mesh)
    affected.forEach((v, s) => {
      const along = [0, 1, 2].reduce((sum, a) => sum + (after[3 * v + a] - before[3 * v + a]) * normals[s][a], 0)
      expect(along).toBeGreaterThanOrEqual(0)
    })
  })

  it('keeps UV-seam duplicates together and writes them to the geometry', () => {
    const base = uvSphere(1, 32, 16)
    const positions = base.positions.slice()
    const mesh = new SculptMesh(positions, base.index, { geometryNormals: base.normals.slice() })
    expect(mesh.vertexCount).toBeLessThan(positions.length / 3)
    // The seam of three's SphereGeometry runs through x < 0, z = 0.
    mesh.dab([-1, 0, 0], settings('expand', { radius: 0.5 }))
    mesh.sync()
    const groups = new Map<string, number[]>()
    const basePositions = base.positions
    for (let g = 0; g < positions.length / 3; g++) {
      const key = `${basePositions[3 * g]},${basePositions[3 * g + 1]},${basePositions[3 * g + 2]}`
      groups.set(key, [...(groups.get(key) ?? []), g])
    }
    let seams = 0
    for (const members of groups.values()) {
      if (members.length < 2) continue
      seams++
      const first = members[0]
      for (const g of members) {
        expect([positions[3 * g], positions[3 * g + 1], positions[3 * g + 2]])
          .toEqual([positions[3 * first], positions[3 * first + 1], positions[3 * first + 2]])
      }
    }
    expect(seams).toBeGreaterThan(0)
    expect(positions).not.toEqual(basePositions)
  })

  it('never writes invalid coordinates and caps the move per dab', () => {
    const mesh = make(lowPolyIrregular())
    const before = worldPositions(mesh)
    for (const brush of ['expand', 'contract', 'thicken', 'thin', 'smooth', 'normalize'] as BrushKind[]) {
      for (let k = 0; k < 30; k++) mesh.dab([0, 1, 0], settings(brush, { radius: 0.8 }))
    }
    // Contract right at the centre must not pass through or produce NaN.
    for (let k = 0; k < 200; k++) mesh.dab(mesh.getCentre(), settings('contract', { radius: 3 }))
    expect(mesh.positions.every(Number.isFinite)).toBe(true)
    const single = make(lowPolyIrregular())
    single.dab([0, 1, 0], settings('expand', { radius: 0.8 }))
    const after = worldPositions(single)
    for (let k = 0; k < before.length; k += 3) {
      expect(Math.hypot(after[k] - before[k], after[k + 1] - before[k + 1], after[k + 2] - before[k + 2]))
        .toBeLessThanOrEqual(0.8 * 0.25 + 1e-9)
    }
  })
})

describe('cursor support', () => {
  it('areaNormal is the mean surface normal under the brush', () => {
    const mesh = make(uvSphere(1, 64, 48), awkwardMatrix())
    const point = surfacePoint(mesh, [0, 0, 1])
    const n = mesh.areaNormal(point, 0.2)!
    const own = Array.from(mesh.worldNormal(mesh.verticesWithin(point, 0.05)[0]))
    expect(Math.hypot(...n)).toBeCloseTo(1)
    expect(n[0] * own[0] + n[1] * own[1] + n[2] * own[2]).toBeGreaterThan(0.97)
    expect(mesh.areaNormal([50, 50, 50], 0.2)).toBeNull()
  })
})
