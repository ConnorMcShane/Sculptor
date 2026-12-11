import { Suspense, useEffect, useMemo, useRef } from 'react'
import { Bounds, Center, Html, OrbitControls, useGLTF } from '@react-three/drei'
import { Canvas, useThree } from '@react-three/fiber'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import * as THREE from 'three'
import type { SculptSettings } from './sculpt/brushes'
import { SculptController } from './sculpt/SculptController'
import type { SculptSession } from './sculpt/session'

export type CameraView = 'front' | 'side' | 'rear'
export type StudioLight = 'balanced' | 'warm' | 'cool'

export type ModelStats = {
  triangles: number
  dimensions: [number, number, number]
}

export type SculptBinding = {
  session: SculptSession
  /** Pointer sculpting is on (the session stays attached when it is off, keeping edits). */
  enabled: boolean
  settings: SculptSettings
  onResizeSteps: (steps: number) => void
}

type ModelViewerProps = {
  url: string
  wireframe: boolean
  /** Show the baked colour texture; off shows plain material colour. */
  showTexture?: boolean
  sculpt?: SculptBinding | null
  background: string
  light: StudioLight
  view: CameraView
  onStats: (stats: ModelStats) => void
  /** Click the model to pick a point. Reports the point in normalised bounding-box coordinates. */
  onPick?: ((centre: [number, number, number]) => void) | null
  /** The picked point, normalised, drawn as a small marker. */
  pick?: [number, number, number] | null
}

const lightColors: Record<StudioLight, string> = {
  balanced: '#fff3de',
  warm: '#ffc28a',
  cool: '#b7d5e0',
}

function eachMaterial(object: THREE.Object3D, apply: (material: THREE.Material) => void) {
  object.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return
    for (const material of Array.isArray(node.material) ? node.material : [node.material]) apply(material)
  })
}

function LoadedModel({
  url,
  wireframe,
  showTexture = true,
  sculpt = null,
  light,
  view,
  onStats,
  onPick = null,
  pick = null,
}: Omit<ModelViewerProps, 'background'>) {
  const { scene } = useGLTF(url)
  const controls = useRef<OrbitControlsImpl | null>(null)
  const camera = useThree((state) => state.camera)
  // One copy per loaded file. Geometry is copied too: sculpting edits it in
  // place, and the loader's cached original must stay untouched.
  const object = useMemo(() => {
    const copy = scene.clone(true)
    copy.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return
      node.geometry = node.geometry.clone()
      node.material = Array.isArray(node.material)
        ? node.material.map((material: THREE.Material) => material.clone())
        : node.material.clone()
    })
    return copy
  }, [scene])
  useEffect(() => {
    eachMaterial(object, (material) => {
      if ('wireframe' in material) material.wireframe = wireframe
    })
  }, [object, wireframe])
  useEffect(() => {
    eachMaterial(object, (material) => {
      if (!('map' in material)) return
      const textured = material as THREE.MeshStandardMaterial
      if (textured.map) textured.userData.sculptorMap = textured.map
      const stored = textured.userData.sculptorMap as THREE.Texture | undefined
      textured.map = showTexture ? stored ?? null : null
      textured.needsUpdate = true
    })
  }, [object, showTexture])
  const session = sculpt?.session
  const sculptEnabled = Boolean(sculpt?.enabled)
  useEffect(() => {
    // Attach on first use; the session keeps its meshes until the model changes.
    if (session && sculptEnabled) session.attach(object, sculpt?.settings.centre ?? 'bounds')
  }, [session, sculptEnabled, object, sculpt?.settings.centre])
  useEffect(() => () => session?.detach(), [session, object])
  const stats = useMemo(() => {
    object.updateMatrixWorld(true)
    const box = new THREE.Box3().setFromObject(object)
    const size = box.getSize(new THREE.Vector3())
    let triangles = 0
    object.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return
      const position = node.geometry.getAttribute('position')
      triangles += node.geometry.index
        ? node.geometry.index.count / 3
        : (position?.count ?? 0) / 3
    })
    return {
      triangles: Math.round(triangles),
      dimensions: [size.x, size.y, size.z] as [number, number, number],
    }
  }, [object])

  useEffect(() => onStats(stats), [onStats, stats])
  const height = stats.dimensions[1]
  useEffect(() => {
    // The model rests on y = 0 (Center top), so orbit around its middle height.
    const mid = height / 2
    const position: Record<CameraView, [number, number, number]> = {
      // Generated models face -Z, so the front camera sits on the -Z side.
      front: [0, mid + 0.4, -3.2],
      side: [3.2, mid + 0.4, 0],
      rear: [0, mid + 0.4, 3.2],
    }
    camera.position.set(...position[view])
    controls.current?.target.set(0, mid, 0)
    controls.current?.update()
  }, [camera, view, height])

  return (
    <>
      <ambientLight intensity={light === 'balanced' ? 1.15 : 0.8} color={lightColors[light]} />
      <directionalLight position={[4, 6, 5]} intensity={3.2} color="#fff6e8" />
      <directionalLight position={[-4, 2, -3]} intensity={1.5} color={lightColors[light]} />
      <gridHelper args={[5, 25, '#42484a', '#303638']} position={[0, -0.001, 0]} />
      <Bounds fit clip margin={1.35}>
        <Center top>
          <primitive
            object={object}
            onClick={onPick ? (event: { stopPropagation: () => void; point: THREE.Vector3 }) => {
              event.stopPropagation()
              const box = new THREE.Box3().setFromObject(object)
              const size = box.getSize(new THREE.Vector3())
              const p = event.point
              const centre: [number, number, number] = [
                size.x > 0 ? (p.x - box.min.x) / size.x : 0.5,
                size.y > 0 ? (p.y - box.min.y) / size.y : 0.5,
                size.z > 0 ? (p.z - box.min.z) / size.z : 0.5,
              ]
              onPick(centre.map((value) => Math.min(1, Math.max(0, value))) as [number, number, number])
            } : undefined}
          />
        </Center>
        {pick && <PickMarker object={object} pick={pick} />}
      </Bounds>
      <OrbitControls ref={controls} makeDefault enableDamping enablePan zoomToCursor minDistance={0.05} maxDistance={9} />
      {sculpt?.enabled && (
        <SculptController session={sculpt.session} settings={sculpt.settings} onResizeSteps={sculpt.onResizeSteps} />
      )}
    </>
  )
}

/** A small sphere at a normalised point on the model. Drawn in the model's own frame. */
function PickMarker({ object, pick }: { object: THREE.Object3D; pick: [number, number, number] }) {
  const position = useMemo(() => {
    object.updateMatrixWorld(true)
    const box = new THREE.Box3().setFromObject(object)
    const size = box.getSize(new THREE.Vector3())
    return [
      box.min.x + pick[0] * size.x,
      box.min.y + pick[1] * size.y,
      box.min.z + pick[2] * size.z,
    ] as [number, number, number]
  }, [object, pick])
  return (
    <mesh position={position}>
      <sphereGeometry args={[0.012, 16, 12]} />
      <meshBasicMaterial color="#ff5a3c" depthTest={false} />
    </mesh>
  )
}

function ParseState() {
  return (
    <Html center>
      <div className="model-parse-state"><span className="spinner" />Parsing GLB</div>
    </Html>
  )
}

export function ModelViewer(props: ModelViewerProps) {
  return (
    <Canvas
      camera={{ position: [0, 0.4, -3.2], fov: 36, near: 0.01, far: 100 }}
      dpr={[1, 1.8]}
      gl={{ antialias: true, alpha: false, powerPreference: 'high-performance' }}
      style={{ background: props.background }}
    >
      <color attach="background" args={[props.background]} />
      <Suspense fallback={<ParseState />}>
        <LoadedModel {...props} />
      </Suspense>
    </Canvas>
  )
}