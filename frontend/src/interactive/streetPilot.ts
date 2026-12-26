import { type Pose, StreetRoute } from './streetRoute'

export class StreetPilot {
  pose: Pose
  s = 0
  private anchor?: Pose
  get free() { return !!this.anchor }

  constructor(readonly path: StreetRoute, at = 0, free = false) {
    this.s = Math.max(0, Math.min(1, at)) * path.length
    this.pose = path.sample(this.s)
    if (free) this.toggle()
  }

  toggle() {
    if (this.anchor) {
      this.pose = this.anchor
      this.anchor = undefined
    } else {
      this.anchor = [...this.pose]
    }
  }

  seek(distance: number) {
    this.anchor = undefined
    this.s = Math.min(this.path.length, Math.max(0, distance))
    this.pose = this.path.sample(this.s)
  }

  move(keys: Set<string>, dt: number) {
    const [x, y, z, yaw, pitch] = this.pose
    const f = Number(keys.has('KeyW')) - Number(keys.has('KeyS'))
    const r = Number(keys.has('KeyD')) - Number(keys.has('KeyA'))
    const lift = this.free ? Number(keys.has('KeyE')) - Number(keys.has('KeyQ')) : 0
    if (!(f || r || lift)) return
    const horizontal = this.free ? f * Math.cos(pitch) : f
    const dx = r * Math.cos(yaw) - horizontal * Math.sin(yaw)
    const dz = -r * Math.sin(yaw) - horizontal * Math.cos(yaw)
    const dy = this.free ? f * Math.sin(pitch) + lift : 0
    const fast = keys.has('ShiftLeft') || keys.has('ShiftRight')
    const travel = dt * (fast ? 4.8 : 1.6)
    const step = travel / Math.max(1, Math.hypot(dx, dy, dz))
    if (this.free) {
      this.pose = [x + dx * step, y + dy * step, z + dz * step, yaw, pitch]
    } else {
      const next = this.path.constrain(x + dx * step, z + dz * step, this.s, travel)
      this.s = next.s
      this.pose = [next.x, next.y, next.z, yaw, pitch]
    }
  }
}
