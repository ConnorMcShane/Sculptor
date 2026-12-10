/// <reference types="node" />
// @vitest-environment node
// Measurement and benchmark report. Skipped unless REPORT=1:
//   REPORT=1 npx vitest run src/sculpt/report.test.ts
import { appendFileSync } from 'node:fs'
import * as THREE from 'three'
import { MeshBVH } from 'three-mesh-bvh'
import { describe, expect, it } from 'vitest'
import { SculptHistory } from './history'
import { SculptMesh } from './SculptMesh'
import { refitRegion } from './session'
import type { BrushKind, DabSettings } from './SculptMesh'
import { irregularSphere, sphereWithVertices } from './testMeshes'
import type { TestMesh } from './testMeshes'

const enabled = process.env.REPORT === '1'
const out = process.env.REPORT_OUT ?? 'sculpt-report.json'
const emit = (title: string, rows: unknown) => appendFileSync(out, `${title}\n${JSON.stringify(rows, null, 1)}\n`)

function make(mesh: TestMesh) {
  return new SculptMesh(mesh.positions.slice(), mesh.index, { geometryNormals: mesh.normals.slice() })
}

function world(mesh: SculptMesh) {
  const out = new Float64Array(mesh.vertexCount * 3)
  const w = new Float64Array(3)
  for (let v = 0; v < mesh.vertexCount; v++) out.set(mesh.worldPosition(v, w), 3 * v)
  return out
}

const stats = (values: number[]) => {
  const mean = values.reduce((a, b) => a + b, 0) / values.length
  const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length
  return { mean, variance, min: Math.min(...values), max: Math.max(...values) }
}

describe.skipIf(!enabled)('sculpt report', () => {
  it('before/after geometry for each brush (irregular sphere, one 20-dab stroke)', () => {
    const rows: Record<string, unknown>[] = []
    const brushes: BrushKind[] = ['expand', 'contract', 'thicken', 'thin', 'smooth', 'normalize']
    for (const brush of brushes) {
      const mesh = make(irregularSphere(40))
      const c = mesh.getCentre()
      const point: [number, number, number] = [0.25, 0.35, 0.9]
      const len = Math.hypot(...point)
      const centre = point.map((x) => x / len) as [number, number, number]
      const settings: DabSettings = { brush, radius: 0.5, strength: 0.5, falloff: 'smooth' }
      const region = mesh.verticesWithin(centre, settings.radius)
      const outside = mesh.vertexCount - region.length
      const before = world(mesh)
      const normals = Array.from(region, (v) => Array.from(mesh.worldNormal(v)))
      const roughBefore = mesh.roughness(region)
      const outsideBefore = mesh.positions.slice()
      mesh.beginStroke()
      for (let k = 0; k < 20; k++) mesh.dab(centre, settings)
      mesh.endStroke()
      const after = world(mesh)
      const radial = (p: Float64Array, v: number) => Math.hypot(p[3 * v] - c[0], p[3 * v + 1] - c[1], p[3 * v + 2] - c[2])
      const rBefore = Array.from(region, (v) => radial(before, v))
      const rAfter = Array.from(region, (v) => radial(after, v))
      const along = Array.from(region, (v, s) =>
        [0, 1, 2].reduce((sum, a) => sum + (after[3 * v + a] - before[3 * v + a]) * normals[s][a], 0))
      let outsideChanged = 0
      const inRegion = new Set(region)
      for (let v = 0; v < mesh.vertexCount; v++) {
        if (inRegion.has(v)) continue
        if ([0, 1, 2].some((a) => mesh.positions[3 * v + a] !== outsideBefore[3 * v + a])) outsideChanged++
      }
      rows.push({
        brush,
        affected: region.length,
        meanRadialBefore: stats(rBefore).mean.toFixed(5),
        meanRadialAfter: stats(rAfter).mean.toFixed(5),
        radialVarianceBefore: stats(rBefore).variance.toExponential(3),
        radialVarianceAfter: stats(rAfter).variance.toExponential(3),
        meanAlongNormal: stats(along).mean.toExponential(3),
        roughnessBefore: roughBefore.toExponential(3),
        roughnessAfter: mesh.roughness(region).toExponential(3),
        outsideVertices: outside,
        outsideChanged,
      })
    }
    emit('GEOMETRY', rows)
    expect(rows).toHaveLength(6)
  })

  it('benchmarks at 10k, 100k and 500k vertices', () => {
    const rows: Record<string, unknown>[] = []
    for (const target of [10_000, 100_000, 500_000]) {
      const source = sphereWithVertices(target)
      const t0 = performance.now()
      const mesh = make(source)
      const buildMs = performance.now() - t0

      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute('position', new THREE.BufferAttribute(source.positions.slice(), 3))
      geometry.setIndex(new THREE.BufferAttribute(source.index, 1))
      const t1 = performance.now()
      const bvh = new MeshBVH(geometry)
      const bvhBuildMs = performance.now() - t1
      const refits: number[] = []
      for (let k = 0; k < 5; k++) {
        const t = performance.now()
        bvh.refit()
        refits.push(performance.now() - t)
      }

      // Default brush: 5% of the model diagonal.
      const radius = 0.05 * mesh.worldDiagonal()
      // Partial refit after a frame's worth of dabs (4 dabs spaced 0.2 r apart).
      const partial: number[] = []
      for (let k = 0; k < 5; k++) {
        const box = new THREE.Box3()
        for (let d = 0; d < 4; d++) {
          const c = new THREE.Vector3(Math.sin(0.1 * k + 0.01 * d), 0.2, Math.cos(0.1 * k + 0.01 * d))
          box.expandByPoint(c.clone().addScalar(-radius)).expandByPoint(c.clone().addScalar(radius))
        }
        const t = performance.now()
        refitRegion(bvh, box)
        partial.push(performance.now() - t)
      }
      const points: [number, number, number][] = []
      for (let k = 0; k < 100; k++) {
        const a = -0.6 + (1.2 * k) / 100
        points.push([Math.sin(a), 0.2, Math.cos(a)])
      }
      // Selection alone.
      const selectTimes: number[] = []
      let affected = 0
      for (const p of points) {
        const t = performance.now()
        affected += mesh.verticesWithin(p, radius).length
        selectTimes.push(performance.now() - t)
      }
      // Full dab (selection + deformation + normals) per brush, then sync.
      const perBrush: Record<string, string> = {}
      const history = new SculptHistory()
      let syncMs = 0
      for (const brush of ['expand', 'contract', 'thicken', 'thin', 'smooth', 'normalize'] as BrushKind[]) {
        mesh.beginStroke()
        const t = performance.now()
        for (const p of points) mesh.dab(p, { brush, radius, strength: 0.5, falloff: 'smooth' })
        perBrush[brush] = ((performance.now() - t) / points.length).toFixed(3)
        const s = performance.now()
        mesh.sync()
        syncMs += performance.now() - s
        history.push(mesh, mesh.endStroke())
      }
      const undoTimes: number[] = []
      for (let k = 0; k < 6; k++) {
        const t = performance.now()
        history.undo()
        undoTimes.push(performance.now() - t)
      }
      const redoTimes: number[] = []
      for (let k = 0; k < 6; k++) {
        const t = performance.now()
        history.redo()
        redoTimes.push(performance.now() - t)
      }
      const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length
      rows.push({
        vertices: mesh.vertexCount,
        triangles: mesh.faces.length / 3,
        buildMs: buildMs.toFixed(1),
        bvhBuildMs: bvhBuildMs.toFixed(1),
        bvhRefitMs: mean(refits).toFixed(2),
        bvhPartialRefitMs: mean(partial).toFixed(2),
        brushRadius: radius.toFixed(4),
        meanAffectedPerDab: Math.round(affected / points.length),
        selectMsPerDab: mean(selectTimes).toFixed(3),
        dabMsPerBrush: perBrush,
        syncMsPerStroke: (syncMs / 6).toFixed(2),
        undoMs: mean(undoTimes).toFixed(2),
        redoMs: mean(redoTimes).toFixed(2),
        undoBytesFor6Strokes: history.bytes(),
        fullCopyBytesPerSnapshot: mesh.positions.byteLength,
      })
    }
    emit('BENCHMARK', rows)
    expect(rows).toHaveLength(3)
  }, 300_000)
})
