import * as THREE from 'three'
import { INTERSECTED, MeshBVH, NOT_INTERSECTED, acceleratedRaycast } from 'three-mesh-bvh'
import { SculptHistory } from './history'
import type { HistoryState } from './history'
import { SculptMesh } from './SculptMesh'
import type { CentreMode, DabSettings } from './SculptMesh'

type Bound = {
  mesh: THREE.Mesh
  sculpt: SculptMesh
  bvh: MeshBVH
  originalRaycast: THREE.Mesh['raycast']
  bvhDirty: boolean
  /** Local-space box around every dab since the last refit; null means refit everything. */
  dirtyBox: THREE.Box3 | null
  matrix: number[]
}

/**
 * Refit only the BVH nodes whose bounds overlap the box. A vertex moved by a
 * dab started inside that dab's sphere, so the (stale) bounds of every node
 * holding it overlap the box of all dabs since the last refit.
 */
export function refitRegion(bvh: MeshBVH, box: THREE.Box3) {
  const nodes = new Set<number>()
  bvh.shapecast({
    intersectsBounds: (bounds, _isLeaf, _score, _depth, nodeIndex) => {
      if (!bounds.intersectsBox(box)) return NOT_INTERSECTED
      nodes.add(nodeIndex)
      return INTERSECTED
    },
    intersectsRange: () => false,
  })
  bvh.refit(nodes)
}

export type SessionState = HistoryState & { modified: boolean }

/** Timing counters, read by the in-app benchmark. */
export type SculptStats = {
  dabs: number
  dabMs: number
  syncMs: number
  refits: number
  refitMs: number
  vertices: number
}

/**
 * One sculpting session on a loaded model: the welded sculpt meshes, their
 * BVHs for raycasting, and the undo history. The viewer owns the three.js
 * objects; the session edits their geometry in place.
 */
export class SculptSession {
  readonly history = new SculptHistory()
  root: THREE.Object3D | null = null
  /** World-space bounding-box diagonal of the model when the session began. */
  diagonal = 1
  stats: SculptStats = { dabs: 0, dabMs: 0, syncMs: 0, refits: 0, refitMs: 0, vertices: 0 }
  private bound: Bound[] = []
  private listeners = new Set<() => void>()
  private state: SessionState = { ...this.history.getState(), modified: false }
  private stroke: Bound | null = null

  constructor() {
    this.history.subscribe(() => this.publish())
  }

  get attached() {
    return this.root !== null
  }

  /** Prepare every mesh under root for sculpting (idempotent). */
  attach(root: THREE.Object3D, centre: CentreMode) {
    if (this.root === root) return
    this.detach()
    root.updateMatrixWorld(true)
    const box = new THREE.Box3().setFromObject(root)
    this.diagonal = box.getSize(new THREE.Vector3()).length() || 1
    root.traverse((node) => {
      if (!(node instanceof THREE.Mesh) || !node.geometry?.getAttribute('position')) return
      const geometry = node.geometry as THREE.BufferGeometry
      ensureFloatAttribute(geometry, 'position')
      if (!geometry.getAttribute('normal')) geometry.computeVertexNormals()
      ensureFloatAttribute(geometry, 'normal')
      const position = geometry.getAttribute('position') as THREE.BufferAttribute
      const normal = geometry.getAttribute('normal') as THREE.BufferAttribute
      const sculpt = new SculptMesh(position.array as Float32Array, geometry.index?.array ?? null, {
        geometryNormals: normal.array as Float32Array,
        matrixWorld: node.matrixWorld.elements,
        centre,
      })
      sculpt.sync()
      position.needsUpdate = true
      normal.needsUpdate = true
      const bvh = new MeshBVH(geometry)
      ;(geometry as THREE.BufferGeometry & { boundsTree?: MeshBVH }).boundsTree = bvh
      const originalRaycast = node.raycast
      node.raycast = acceleratedRaycast
      this.bound.push({
        mesh: node, sculpt, bvh, originalRaycast, bvhDirty: false, dirtyBox: new THREE.Box3(),
        matrix: node.matrixWorld.elements.slice(),
      })
      this.stats.vertices += sculpt.vertexCount
    })
    this.root = root
    // Diagnostics handle for local benchmarking (timings in this.stats).
    ;(globalThis as { __sculptorSession?: SculptSession }).__sculptorSession = this
    this.publish()
  }

  /** Stop sculpting: drop BVHs and restore raycasting. Geometry keeps its edits. */
  detach() {
    for (const b of this.bound) {
      b.mesh.raycast = b.originalRaycast
      delete (b.mesh.geometry as THREE.BufferGeometry & { boundsTree?: MeshBVH }).boundsTree
    }
    this.bound = []
    this.root = null
    this.stroke = null
  }

  meshes(): THREE.Mesh[] {
    return this.bound.map((b) => b.mesh)
  }

  /** Surface direction under the brush (the Expand and Contract direction), for orienting the cursor ring. */
  areaNormal(mesh: THREE.Mesh, point: ArrayLike<number>, radius: number, view?: ArrayLike<number>) {
    return this.bound.find((item) => item.mesh === mesh)?.sculpt.areaNormal(point, radius, view) ?? null
  }

  setCentreMode(mode: CentreMode) {
    for (const b of this.bound) b.sculpt.setCentreMode(mode)
  }

  get isStroking() {
    return this.stroke !== null
  }

  /** Begin a stroke on the mesh under the cursor. */
  beginStroke(mesh: THREE.Mesh) {
    const b = this.bound.find((item) => item.mesh === mesh)
    if (!b) return false
    this.syncMatrix(b)
    b.sculpt.beginStroke()
    this.stroke = b
    return true
  }

  /** Apply dabs at world-space points within the current stroke. */
  dabs(points: ArrayLike<number>[], settings: DabSettings) {
    const b = this.stroke
    if (!b || points.length === 0) return
    const t0 = performance.now()
    const inverse = new THREE.Matrix4().copy(b.mesh.matrixWorld).invert()
    const local = new THREE.Vector3()
    const half = b.sculpt.localRadiusExtents(settings.radius)
    for (const point of points) {
      b.sculpt.dab(point, settings)
      local.fromArray(point as number[]).applyMatrix4(inverse)
      b.dirtyBox?.expandByPoint(new THREE.Vector3(local.x - half[0], local.y - half[1], local.z - half[2]))
      b.dirtyBox?.expandByPoint(new THREE.Vector3(local.x + half[0], local.y + half[1], local.z + half[2]))
    }
    const t1 = performance.now()
    this.flush(b)
    const t2 = performance.now()
    this.stats.dabs += points.length
    this.stats.dabMs += t1 - t0
    this.stats.syncMs += t2 - t1
  }

  endStroke() {
    const b = this.stroke
    if (!b) return
    this.stroke = null
    const record = b.sculpt.endStroke()
    this.flush(b)
    this.finish(b)
    this.history.push(b.sculpt, record)
  }

  undo() {
    if (this.stroke) return
    const sculpt = this.history.undo()
    const b = this.bound.find((item) => item.sculpt === sculpt)
    if (b) this.finish(b, true)
  }

  redo() {
    if (this.stroke) return
    const sculpt = this.history.redo()
    const b = this.bound.find((item) => item.sculpt === sculpt)
    if (b) this.finish(b, true)
  }

  /** Restore the mesh as it was when the session began, and clear history. */
  reset() {
    if (this.stroke) return
    for (const b of this.bound) {
      b.sculpt.reset()
      this.finish(b, true)
    }
    this.history.clear()
  }

  /** Refit BVHs changed since the last frame (called once per frame). */
  refitIfDirty() {
    for (const b of this.bound) {
      if (!b.bvhDirty) continue
      const t0 = performance.now()
      if (b.dirtyBox && !b.dirtyBox.isEmpty()) refitRegion(b.bvh, b.dirtyBox)
      else b.bvh.refit()
      b.bvhDirty = false
      b.dirtyBox = new THREE.Box3()
      this.stats.refits++
      this.stats.refitMs += performance.now() - t0
    }
  }

  /** The model as a binary GLB, with textures, for saving. */
  async exportGLB(): Promise<ArrayBuffer> {
    const root = this.root
    if (!root) throw new Error('Nothing to save: sculpt mode has not been used on this model.')
    const { GLTFExporter } = await import('three/examples/jsm/exporters/GLTFExporter.js')
    // The texture toggle stores the map aside; put it back for the export.
    const restore: (() => void)[] = []
    root.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return
      for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
        const stored = material.userData.sculptorMap as THREE.Texture | undefined
        if (stored && 'map' in material && !material.map) {
          material.map = stored
          restore.push(() => {
            material.map = null
          })
        }
      }
    })
    try {
      const result = await new GLTFExporter().parseAsync(root, { binary: true })
      if (!(result instanceof ArrayBuffer)) throw new Error('The exporter did not produce a binary GLB.')
      return result
    } finally {
      for (const undo of restore) undo()
    }
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  getState = () => this.state

  private syncMatrix(b: Bound) {
    b.mesh.updateWorldMatrix(true, false)
    const elements = b.mesh.matrixWorld.elements
    if (elements.some((value, k) => value !== b.matrix[k])) {
      b.matrix = elements.slice()
      b.sculpt.setMatrix(elements)
    }
  }

  /** Copy changed vertices into the geometry and mark the GPU ranges. */
  private flush(b: Bound) {
    const range = b.sculpt.sync()
    if (!range) return
    const geometry = b.mesh.geometry as THREE.BufferGeometry
    for (const name of ['position', 'normal']) {
      const attribute = geometry.getAttribute(name) as THREE.BufferAttribute
      attribute.addUpdateRange(range.start * 3, (range.end - range.start + 1) * 3)
      attribute.needsUpdate = true
    }
    b.bvhDirty = true
  }

  private finish(b: Bound, flush = false) {
    if (flush) {
      this.flush(b)
      b.dirtyBox = null // Undo, redo and reset move arbitrary vertices: refit everything.
    }
    this.refitIfDirty()
    const geometry = b.mesh.geometry as THREE.BufferGeometry
    geometry.computeBoundingSphere()
    geometry.computeBoundingBox()
    this.publish()
  }

  private publish() {
    this.state = { ...this.history.getState(), modified: this.bound.some((b) => b.sculpt.isModified()) }
    for (const listener of this.listeners) listener()
  }
}

/** Sculpting needs a plain Float32 attribute (not interleaved or quantised). */
function ensureFloatAttribute(geometry: THREE.BufferGeometry, name: string) {
  const attribute = geometry.getAttribute(name)
  if (!attribute) return
  const plain = attribute instanceof THREE.BufferAttribute && attribute.array instanceof Float32Array &&
    !attribute.normalized
  if (plain) return
  const array = new Float32Array(attribute.count * 3)
  for (let i = 0; i < attribute.count; i++) {
    array[3 * i] = attribute.getX(i)
    array[3 * i + 1] = attribute.getY(i)
    array[3 * i + 2] = attribute.getZ(i)
  }
  geometry.setAttribute(name, new THREE.BufferAttribute(array, 3))
}
