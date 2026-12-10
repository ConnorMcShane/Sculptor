// Deterministic meshes for sculpting tests and benchmarks.
import * as THREE from 'three'

export type TestMesh = { positions: Float32Array; index: Uint32Array; normals: Float32Array; matrix?: number[] }

function fromGeometry(geometry: THREE.BufferGeometry): TestMesh {
  const indexed = geometry.index ? geometry : geometry.toNonIndexed()
  if (!indexed.getAttribute('normal')) indexed.computeVertexNormals()
  return {
    positions: Float32Array.from(indexed.getAttribute('position').array as ArrayLike<number>),
    index: Uint32Array.from(indexed.index ? (indexed.index.array as ArrayLike<number>) : []),
    normals: Float32Array.from(indexed.getAttribute('normal').array as ArrayLike<number>),
  }
}

/** UV sphere. three's SphereGeometry duplicates seam and pole vertices, which exercises welding. */
export function uvSphere(radius = 1, widthSegments = 48, heightSegments = 32): TestMesh {
  return fromGeometry(new THREE.SphereGeometry(radius, widthSegments, heightSegments))
}

/** Closed cylinder along y. */
export function cylinder(radius = 0.5, height = 2, radial = 48, heightSegments = 24): TestMesh {
  return fromGeometry(new THREE.CylinderGeometry(radius, radius, height, radial, heightSegments, false))
}

/** Seeded pseudo-random numbers in [0, 1). */
export function rng(seed: number) {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Icosphere with protrusions, dents and fine noise, all from a fixed seed. */
export function irregularSphere(detail = 24, seed = 7): TestMesh {
  const geometry = mergeVertices(new THREE.IcosahedronGeometry(1, detail))
  const random = rng(seed)
  const bumps = Array.from({ length: 6 }, (_, k) => {
    const dir = new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).normalize()
    return { dir, height: k % 2 === 0 ? 0.18 : -0.14, width: 0.25 + 0.1 * random() }
  })
  const position = geometry.getAttribute('position')
  const v = new THREE.Vector3()
  for (let i = 0; i < position.count; i++) {
    v.fromBufferAttribute(position, i)
    const dir = v.clone().normalize()
    let r = 1 + 0.02 * (random() - 0.5)
    for (const bump of bumps) {
      const angle = dir.angleTo(bump.dir)
      r += bump.height * Math.exp(-((angle / bump.width) ** 2))
    }
    v.copy(dir).multiplyScalar(r)
    position.setXYZ(i, v.x, v.y, v.z)
  }
  geometry.computeVertexNormals()
  return fromGeometry(geometry)
}

/**
 * Low-poly closed mesh with very uneven vertex density: latitude rings crowd
 * toward the north pole and ring sizes vary.
 */
export function lowPolyIrregular(): TestMesh {
  const random = rng(3)
  const rings = 10
  const positions: number[] = [0, 1, 0]
  const ringStarts: number[] = []
  const ringSizes: number[] = []
  for (let r = 1; r < rings; r++) {
    const t = (r / rings) ** 2.2
    const polar = t * Math.PI
    const size = 5 + Math.floor(random() * 9)
    ringStarts.push(positions.length / 3)
    ringSizes.push(size)
    const offset = random() * Math.PI * 2
    for (let k = 0; k < size; k++) {
      const azimuth = offset + (k / size) * Math.PI * 2 + 0.2 * (random() - 0.5)
      positions.push(Math.sin(polar) * Math.cos(azimuth), Math.cos(polar), Math.sin(polar) * Math.sin(azimuth))
    }
  }
  const south = positions.length / 3
  positions.push(0, -1, 0)
  const index: number[] = []
  // Pole fans.
  for (let k = 0; k < ringSizes[0]; k++) {
    index.push(0, ringStarts[0] + ((k + 1) % ringSizes[0]), ringStarts[0] + k)
  }
  const last = ringSizes.length - 1
  for (let k = 0; k < ringSizes[last]; k++) {
    index.push(south, ringStarts[last] + k, ringStarts[last] + ((k + 1) % ringSizes[last]))
  }
  // Stitch neighbouring rings of different sizes by walking both in angle order.
  for (let r = 0; r < last; r++) {
    const a = ringStarts[r], na = ringSizes[r]
    const b = ringStarts[r + 1], nb = ringSizes[r + 1]
    let i = 0, j = 0
    while (i < na || j < nb) {
      const ai = a + (i % na), aj = a + ((i + 1) % na)
      const bi = b + (j % nb), bj = b + ((j + 1) % nb)
      if (j >= nb || (i < na && (i + 1) / na <= (j + 1) / nb)) {
        index.push(ai, aj, bi)
        i++
      } else {
        index.push(ai, bj, bi)
        j++
      }
    }
  }
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geometry.setIndex(index)
  geometry.computeVertexNormals()
  return fromGeometry(geometry)
}

/** A world matrix with translation, rotation and non-uniform scale. */
export function awkwardMatrix(): number[] {
  const m = new THREE.Matrix4().compose(
    new THREE.Vector3(2, -1, 0.5),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(0.4, -0.7, 0.25)),
    new THREE.Vector3(1.5, 0.7, 1.2),
  )
  return m.elements.slice()
}

/** Apply a column-major matrix to positions, returning a new array. */
export function bake(positions: Float32Array, matrix: number[]): Float32Array {
  const m = new THREE.Matrix4().fromArray(matrix)
  const out = new Float32Array(positions.length)
  const v = new THREE.Vector3()
  for (let i = 0; i < positions.length; i += 3) {
    v.set(positions[i], positions[i + 1], positions[i + 2]).applyMatrix4(m)
    out[i] = v.x; out[i + 1] = v.y; out[i + 2] = v.z
  }
  return out
}

function mergeVertices(geometry: THREE.BufferGeometry): THREE.BufferGeometry {
  // Icosahedron geometry is non-indexed; index it by exact position.
  const source = geometry.getAttribute('position')
  const map = new Map<string, number>()
  const positions: number[] = []
  const index: number[] = []
  for (let i = 0; i < source.count; i++) {
    const key = `${source.getX(i).toFixed(6)},${source.getY(i).toFixed(6)},${source.getZ(i).toFixed(6)}`
    let id = map.get(key)
    if (id === undefined) {
      id = positions.length / 3
      map.set(key, id)
      positions.push(source.getX(i), source.getY(i), source.getZ(i))
    }
    index.push(id)
  }
  const out = new THREE.BufferGeometry()
  out.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  out.setIndex(index)
  return out
}

/** Sphere with roughly n vertices (for benchmarks). */
export function sphereWithVertices(n: number): TestMesh {
  const segments = Math.max(8, Math.round(Math.sqrt(n / 2)))
  return uvSphere(1, 2 * segments, segments)
}

/**
 * A unit sphere with a seam like a region merge leaves: a narrow ridge
 * around the equator plus a small step (the upper half sits slightly higher).
 */
export function seamSphere(widthSegments = 240, heightSegments = 180): TestMesh {
  const mesh = uvSphere(1, widthSegments, heightSegments)
  const p = mesh.positions
  for (let v = 0; v < p.length / 3; v++) {
    const x = p[3 * v], y = p[3 * v + 1], z = p[3 * v + 2]
    const r = Math.hypot(x, y, z)
    const latitude = Math.PI / 2 - Math.acos(y / r)
    const ridge = 0.012 * Math.exp(-((latitude / 0.02) ** 2))
    const step = 0.006 / (1 + Math.exp(-latitude / 0.006))
    const s = (r + ridge + step) / r
    p[3 * v] *= s; p[3 * v + 1] *= s; p[3 * v + 2] *= s
  }
  return { ...mesh, normals: recomputedNormals(mesh.positions, mesh.index) }
}

/** A flat 2 x 2 grid in the xy plane with a thin fin standing up along y = 0. */
export function finPlane(segments = 160, height = 0.2, halfWidth = 0.03): TestMesh {
  const mesh = fromGeometry(new THREE.PlaneGeometry(2, 2, segments, segments))
  const p = mesh.positions
  for (let v = 0; v < p.length / 3; v++) p[3 * v + 2] = height * Math.exp(-((p[3 * v + 1] / halfWidth) ** 2))
  return { ...mesh, normals: recomputedNormals(mesh.positions, mesh.index) }
}

function recomputedNormals(positions: Float32Array, index: Uint32Array): Float32Array {
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setIndex(new THREE.BufferAttribute(index, 1))
  geometry.computeVertexNormals()
  return (geometry.getAttribute('normal') as THREE.BufferAttribute).array as Float32Array
}

/** A flat 2 x 2 grid in the xy plane, facing +z. */
export function flatPlane(segments = 80): TestMesh {
  return fromGeometry(new THREE.PlaneGeometry(2, 2, segments, segments))
}
