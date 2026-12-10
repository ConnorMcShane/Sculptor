import { useEffect, useMemo, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'
import type { SculptSettings } from './brushes'
import type { SculptSession } from './session'

/** Dabs are spaced this share of the radius apart along a stroke. */
const DAB_SPACING = 0.2
/** At most this many raycasts fill in one pointer move. */
const MAX_FILL = 48
/** Pixels of wheel travel per brush-size step. */
const WHEEL_STEP_PX = 60

type OrbitLike = { enabled: boolean }

/**
 * Pointer interaction for sculpt mode, inside the R3F canvas: raycasts the
 * surface under the cursor, draws the brush ring, turns drags into dabs and
 * Shift + scroll into brush resizing. Normal orbit, pan and zoom carry on
 * when the pointer is not on the model.
 */
export function SculptController({
  session,
  settings,
  onResizeSteps,
}: {
  session: SculptSession
  settings: SculptSettings
  onResizeSteps: (steps: number) => void
}) {
  const gl = useThree((state) => state.gl)
  const camera = useThree((state) => state.camera)
  const controls = useThree((state) => state.controls) as unknown as OrbitLike | null
  const live = useRef(settings)
  const resize = useRef(onResizeSteps)
  useEffect(() => {
    live.current = settings
    resize.current = onResizeSteps
  }, [settings, onResizeSteps])
  useEffect(() => session.setCentreMode(settings.centre), [session, settings.centre])

  const ring = useMemo(() => {
    const geometry = new THREE.RingGeometry(0.93, 1, 72)
    const material = new THREE.MeshBasicMaterial({
      color: '#f0b45c', transparent: true, opacity: 0.95, depthTest: false, side: THREE.DoubleSide,
    })
    const mesh = new THREE.Mesh(geometry, material)
    mesh.renderOrder = 999
    mesh.visible = false
    mesh.raycast = () => {}
    const dot = new THREE.Mesh(new THREE.CircleGeometry(0.035, 16), material)
    dot.raycast = () => {}
    mesh.add(dot)
    return mesh
  }, [])
  useEffect(() => () => {
    ring.geometry.dispose()
    ;(ring.material as THREE.Material).dispose()
  }, [ring])

  useEffect(() => {
    const element = gl.domElement
    const raycaster = new THREE.Raycaster()
    ;(raycaster as THREE.Raycaster & { firstHitOnly?: boolean }).firstHitOnly = true
    const ndc = new THREE.Vector2()
    const normalMatrix = new THREE.Matrix3()
    const up = new THREE.Vector3(0, 0, 1)
    const worldNormal = new THREE.Vector3()
    let pointerId: number | null = null
    let lastScreen: [number, number] | null = null
    let lastDab: THREE.Vector3 | null = null
    let strokeMesh: THREE.Mesh | null = null
    let wheelTravel = 0

    const radius = () => (live.current.size / 100) * session.diagonal

    const cast = (clientX: number, clientY: number, only?: THREE.Mesh) => {
      const rect = element.getBoundingClientRect()
      ndc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1)
      raycaster.setFromCamera(ndc, camera)
      const hits = raycaster.intersectObjects(only ? [only] : session.meshes(), false)
      return hits[0] ?? null
    }

    const showRing = (hit: THREE.Intersection | null) => {
      if (!hit || !hit.face) {
        ring.visible = false
        element.style.cursor = ''
        return
      }
      // Orient by the mean normal under the brush, not the single face hit,
      // so the ring sits the way the affected area faces.
      const area = session.areaNormal(hit.object as THREE.Mesh, hit.point.toArray(), radius(), raycaster.ray.direction.toArray())
      if (area) worldNormal.set(area[0], area[1], area[2])
      else {
        normalMatrix.getNormalMatrix(hit.object.matrixWorld)
        worldNormal.copy(hit.face.normal).applyMatrix3(normalMatrix).normalize()
      }
      // Face the camera side, so the ring is never seen from behind.
      if (worldNormal.dot(raycaster.ray.direction) > 0) worldNormal.negate()
      ring.position.copy(hit.point).addScaledVector(worldNormal, radius() * 0.01)
      ring.quaternion.setFromUnitVectors(up, worldNormal)
      ring.scale.setScalar(radius())
      ring.visible = true
      element.style.cursor = 'crosshair'
    }

    const dabSettings = () => ({
      brush: live.current.brush,
      radius: radius(),
      strength: live.current.strength / 100,
      falloff: live.current.falloff,
      view: raycaster.ray.direction.toArray(),
    })

    const onPointerDown = (event: PointerEvent) => {
      if (event.button !== 0 || pointerId !== null) return
      const hit = cast(event.clientX, event.clientY)
      if (!hit) return // Orbit as usual.
      const mesh = hit.object as THREE.Mesh
      if (!session.beginStroke(mesh)) return
      // Stop the orbit controls from taking this drag.
      if (controls) controls.enabled = false
      event.preventDefault()
      event.stopImmediatePropagation()
      element.setPointerCapture(event.pointerId)
      pointerId = event.pointerId
      strokeMesh = mesh
      lastScreen = [event.clientX, event.clientY]
      lastDab = hit.point.clone()
      session.dabs([hit.point.toArray()], dabSettings())
      showRing(hit)
    }

    const onPointerMove = (event: PointerEvent) => {
      if (pointerId === null) {
        if (event.buttons === 0) showRing(cast(event.clientX, event.clientY))
        else ring.visible = false // Orbiting or panning.
        return
      }
      if (event.pointerId !== pointerId || !strokeMesh || !lastScreen || !lastDab) return
      // Fill the gap since the last event with surface samples, so fast
      // strokes stay continuous.
      const end = cast(event.clientX, event.clientY, strokeMesh)
      const spacing = Math.max(radius() * DAB_SPACING, 1e-6)
      const gap = end ? end.point.distanceTo(lastDab) : spacing
      const samples = Math.min(MAX_FILL, Math.max(1, Math.ceil(gap / spacing)))
      const points: number[][] = []
      let lastHit: THREE.Intersection | null = null
      for (let k = 1; k <= samples; k++) {
        const t = k / samples
        const hit = k === samples ? end : cast(
          lastScreen[0] + (event.clientX - lastScreen[0]) * t,
          lastScreen[1] + (event.clientY - lastScreen[1]) * t,
          strokeMesh,
        )
        if (!hit) continue
        lastHit = hit
        if (hit.point.distanceTo(lastDab) >= spacing) {
          points.push(hit.point.toArray())
          lastDab.copy(hit.point)
        }
      }
      session.dabs(points, dabSettings())
      lastScreen = [event.clientX, event.clientY]
      showRing(lastHit)
    }

    const finish = (event: PointerEvent) => {
      if (pointerId === null || event.pointerId !== pointerId) return
      if (element.hasPointerCapture(pointerId)) element.releasePointerCapture(pointerId)
      pointerId = null
      strokeMesh = null
      lastScreen = null
      lastDab = null
      session.endStroke()
      if (controls) controls.enabled = true
    }

    const onWheel = (event: WheelEvent) => {
      if (!event.shiftKey) return // Plain scroll zooms as usual.
      event.preventDefault()
      event.stopImmediatePropagation()
      // Some browsers turn Shift + vertical scroll into horizontal scroll.
      let delta = Math.abs(event.deltaY) >= Math.abs(event.deltaX) ? event.deltaY : event.deltaX
      if (event.deltaMode === 1) delta *= 33
      wheelTravel += delta
      const steps = Math.trunc(wheelTravel / WHEEL_STEP_PX)
      if (steps !== 0) {
        wheelTravel -= steps * WHEEL_STEP_PX
        // Scrolling up grows the brush.
        resize.current(-steps)
      }
    }

    const onLeave = () => {
      if (pointerId === null) {
        ring.visible = false
        element.style.cursor = ''
      }
    }

    // Capture listeners on the canvas run before the orbit controls' own.
    element.addEventListener('pointerdown', onPointerDown, { capture: true })
    element.addEventListener('pointermove', onPointerMove)
    element.addEventListener('pointerup', finish)
    element.addEventListener('pointercancel', finish)
    element.addEventListener('pointerleave', onLeave)
    element.addEventListener('wheel', onWheel, { capture: true, passive: false })
    return () => {
      element.removeEventListener('pointerdown', onPointerDown, { capture: true })
      element.removeEventListener('pointermove', onPointerMove)
      element.removeEventListener('pointerup', finish)
      element.removeEventListener('pointercancel', finish)
      element.removeEventListener('pointerleave', onLeave)
      element.removeEventListener('wheel', onWheel, { capture: true })
      if (session.isStroking) session.endStroke()
      if (controls) controls.enabled = true
      ring.visible = false
      element.style.cursor = ''
    }
  }, [gl, camera, controls, session, ring])

  useFrame(() => {
    session.refitIfDirty()
    // Follow size changes (slider, [ ], Shift + scroll) while hovering.
    if (ring.visible) ring.scale.setScalar((live.current.size / 100) * session.diagonal)
  })

  return <primitive object={ring} />
}
