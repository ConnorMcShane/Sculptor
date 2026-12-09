import { Suspense, useEffect, useMemo, useRef } from 'react'
import { Bounds, Center, Html, OrbitControls, useGLTF } from '@react-three/drei'
import { Canvas, useThree } from '@react-three/fiber'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import * as THREE from 'three'

export type CameraView = 'front' | 'side' | 'rear'
export type StudioLight = 'balanced' | 'warm' | 'cool'

export type ModelStats = {
  triangles: number
  dimensions: [number, number, number]
}

type ModelViewerProps = {
  url: string
  wireframe: boolean
  background: string
  light: StudioLight
  view: CameraView
  onStats: (stats: ModelStats) => void
}

const lightColors: Record<StudioLight, string> = {
  balanced: '#fff3de',
  warm: '#ffc28a',
  cool: '#b7d5e0',
}

function LoadedModel({
  url,
  wireframe,
  light,
  view,
  onStats,
}: Omit<ModelViewerProps, 'background'>) {
  const { scene } = useGLTF(url)
  const controls = useRef<OrbitControlsImpl | null>(null)
  const camera = useThree((state) => state.camera)
  const object = useMemo(() => {
    const copy = scene.clone(true)
    copy.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return
      const cloneMaterial = (material: THREE.Material) => {
        const next = material.clone()
        if ('wireframe' in next) next.wireframe = wireframe
        return next
      }
      node.material = Array.isArray(node.material)
        ? node.material.map(cloneMaterial)
        : cloneMaterial(node.material)
    })
    return copy
  }, [scene, wireframe])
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
      <Bounds fit clip observe margin={1.35}>
        <Center top>
          <primitive object={object} />
        </Center>
      </Bounds>
      <OrbitControls ref={controls} makeDefault enableDamping enablePan minDistance={1.2} maxDistance={9} />
    </>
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