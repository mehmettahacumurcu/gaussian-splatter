export type Pose = [number, number, number, number, number] // eye xyz, yaw, pitch
export interface Street {
  version: number
  title: string
  source: string
  names: string[]
  splats?: number
  transform: number[][]
  route: Pose[]
  fov: number
  reference: string[] | null
  halfWidth: number
  length: number
}

export class StreetRoute {
  readonly distances = [0]
  readonly length: number
  constructor(readonly route: Pose[], readonly width: number) {
    for (let i = 1; i < route.length; i++) {
      const a = route[i - 1], b = route[i]
      this.distances.push(this.distances[i - 1] + Math.hypot(a[0] - b[0], a[2] - b[2]))
    }
    this.length = this.distances[this.distances.length - 1]
    if (!(this.length > 0 && width > 0)) throw Error('Geçersiz rota')
  }

  sample(s: number): Pose {
    const end = this.distances.findIndex(d => d > s)
    if (end < 0) return [...this.route[this.route.length - 1]]
    if (!end) return [...this.route[0]]
    const t = (s - this.distances[end - 1]) / (this.distances[end] - this.distances[end - 1])
    return this.route[end - 1].map((v, i) => v + (this.route[end][i] - v) * t) as Pose
  }

  // Nearest point on the XZ polyline, with a capped lateral offset.
  // Eye height tracks the local centerline slope, including on turns.
  constrain(x: number, z: number, previous: number, travel: number) {
    let best = Infinity, s = previous
    for (let i = 1; i < this.route.length; i++) {
      const a = this.route[i - 1], b = this.route[i]
      const dx = b[0] - a[0], dz = b[2] - a[2]
      const len = this.distances[i] - this.distances[i - 1]
      if (!len) continue
      const t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (z - a[2]) * dz) / (len * len)))
      const candidate = this.distances[i - 1] + t * len
      if (Math.abs(candidate - previous) > travel + this.width * 2) continue
      const d = Math.hypot(x - a[0] - dx * t, z - a[2] - dz * t)
      if (d < best) { best = d; s = candidate }
    }
    const [cx, y, cz] = this.sample(s)
    // Flat end caps keep the camera from backing out of the observed path.
    if (s === 0 || s === this.length) {
      const [tx, , tz] = this.sample(s === 0 ? 1e-4 : this.length - 1e-4)
      const dx = tx - cx, dz = tz - cz
      const along = ((x - cx) * dx + (z - cz) * dz) / (dx * dx + dz * dz)
      x -= dx * along
      z -= dz * along
    }
    const ratio = Math.min(1, this.width / Math.hypot(x - cx, z - cz))
    return { x: cx + (x - cx) * ratio, y, z: cz + (z - cz) * ratio, s }
  }
}
