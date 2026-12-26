import { useEffect, useRef, useState } from 'react'
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark'
import * as THREE from 'three'
import { StreetRoute, type Street } from './streetRoute'
import { StreetPilot } from './streetPilot'
import './street.css'

export function StreetViewer({ slug }: { slug: string }) {
  const host = useRef<HTMLDivElement>(null)
  const slider = useRef<HTMLInputElement>(null)
  const query = new URLSearchParams(location.search)
  const [free, setFree] = useState(query.get('free') === '1')
  const [playing, setPlaying] = useState(!free && query.get('play') === '1')
  const [status, setStatus] = useState('Sokak yükleniyor…')
  const [info, setInfo] = useState<Street>()
  const control = useRef({ playing, free, at: Number(query.get('at')) || 0, pilot: null as StreetPilot | null })

  function toggleFree() {
    const state = control.current
    if (!state.pilot) return
    state.playing = false
    setPlaying(false)
    state.pilot.toggle()
    setFree(state.pilot.free)
  }

  useEffect(() => {
    const div = host.current!
    const abort = new AbortController()
    const { signal } = abort
    const state = control.current
    let cleanup: (() => void) | undefined
    async function start() {
      if (!/^[a-zA-Z0-9_-]+$/.test(slug)) throw Error('Geçersiz sokak adı')
      const base = '/worlds/' + slug + '/output/world/street'
      const res = await fetch(base + '.json', { signal })
      if (!res.ok) throw Error('Sokak bulunamadı · ' + slug)
      const data: Street = await res.json()
      if (signal.aborted) return
      const path = new StreetRoute(data.route, data.halfWidth)
      setInfo(data)
      const renderer = new THREE.WebGLRenderer({ antialias: false })
      const canvas = renderer.domElement
      div.appendChild(canvas)
      const scene = new THREE.Scene()
      const camera = new THREE.PerspectiveCamera(data.fov, 1, 0.01, 10000)
      const spark = new SparkRenderer({ renderer })
      const mesh = new SplatMesh({ url: base + '.ply' })
      const transform = new THREE.Matrix4().fromArray(data.transform.flat()).transpose()
      transform.decompose(mesh.position, mesh.quaternion, mesh.scale)
      scene.add(spark, mesh)
      const size = new ResizeObserver(() => {
        const { clientWidth: w, clientHeight: h } = div
        if (!w || !h) return
        renderer.setSize(w, h)
        camera.aspect = w / h
        camera.updateProjectionMatrix()
      })
      size.observe(div)
      cleanup = () => {
        size.disconnect()
        renderer.setAnimationLoop(null)
        mesh.dispose()
        spark.defaultView.dispose()
        spark.material.dispose()
        spark.geometry.dispose()
        renderer.dispose()
        canvas.remove()
      }
      await mesh.initialized
      if (signal.aborted) return
      setStatus('')
      const keys = new Set<string>()
      let last = performance.now()
      const pilot = new StreetPilot(path, state.at, state.free)
      state.pilot = pilot
      function pause() {
        if (state.playing) { state.playing = false; setPlaying(false) }
      }
      window.addEventListener('keydown', e => {
        if (e.ctrlKey || e.metaKey || e.altKey) return
        if (e.code === 'KeyF' && !e.repeat) {
          keys.clear()
          toggleFree()
        }
        if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ShiftLeft', 'ShiftRight'].includes(e.code)
          || (pilot.free && ['KeyQ', 'KeyE'].includes(e.code))) {
          if (!e.shiftKey || e.code.startsWith('Key')) pause()
          keys.add(e.code)
        }
      }, { signal })
      window.addEventListener('keyup', e => keys.delete(e.code), { signal })
      window.addEventListener('blur', () => keys.clear(), { signal })
      canvas.addEventListener('pointerdown', e => canvas.setPointerCapture(e.pointerId), { signal })
      canvas.addEventListener('pointermove', e => {
        if (!canvas.hasPointerCapture(e.pointerId)) return
        pause()
        pilot.pose[3] -= e.movementX * 0.003
        pilot.pose[4] = Math.min(1.5, Math.max(-1.5, pilot.pose[4] - e.movementY * 0.003))
      }, { signal })
      renderer.setAnimationLoop(now => {
        const dt = Math.max(0, Math.min((now - last) / 1000, 0.1))
        last = now
        if (state.playing) {
          pilot.seek(pilot.s + dt * 1.35)
          if (pilot.s >= path.length) pause()
        } else if (keys.size) {
          pilot.move(keys, dt)
        }
        const [x, y, z, yaw, pitch] = pilot.pose
        camera.position.set(x, y, z)
        camera.rotation.set(pitch, yaw, 0, 'YXZ')
        if (slider.current) slider.current.value = String(pilot.s / path.length)
        renderer.render(scene, camera)
      })
    }
    start().catch(e => { if (!signal.aborted) setStatus(String(e)) })
    return () => { abort.abort(); cleanup?.() }
  }, [slug])

  return <div className="street">
    <div className="street-stage" ref={host} />
    {status && <div role="status">{status}</div>}
    {info && <div className="street-label">
      <strong>{info.title}</strong>
      <span>{info.source} · {info.names.length} poz · {info.reference ? info.length.toFixed(1) + ' m (tek referans)' : 'Ölçek kalibre edilmedi'}</span>
      {info.splats && <span>{info.splats.toLocaleString('tr-TR')} Gaussian</span>}
    </div>}
    <div className="street-controls">
      <button disabled={!!status} onClick={toggleFree} title="F">
        {free ? 'Rotaya dön' : 'Serbest gez'} [F]
      </button>
      <button className="street-play" disabled={!!status} onClick={() => {
        const pilot = control.current.pilot
        if (!playing && pilot) {
          pilot.seek(pilot.s >= pilot.path.length ? 0 : pilot.s)
          setFree(false)
        }
        control.current.playing = !playing
        setPlaying(!playing)
      }}>{playing ? 'Duraklat' : 'Rotayı izle'}</button>
      <input type="range" aria-label="Rota konumu" disabled={!!status} ref={slider} min="0" max="1" step="0.0001" defaultValue={0}
        onChange={e => {
          const pilot = control.current.pilot
          if (!pilot) return
          pilot.seek(Number(e.target.value) * pilot.path.length)
          setFree(false)
        }} />
      <span>{free ? 'WASD uç · Q aşağı · E yukarı' : 'WASD ile yürü'} · Shift hızlan · Sürükle ve bak</span>
    </div>
  </div>
}
