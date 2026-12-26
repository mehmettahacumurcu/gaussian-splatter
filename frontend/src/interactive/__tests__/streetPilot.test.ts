import { describe, it, expect } from 'vitest'
import { StreetRoute } from '../streetRoute'
import { StreetPilot } from '../streetPilot'

describe('street free flight', () => {
  const path = new StreetRoute([[0, 1.5, 0, 0, 0], [0, 2.5, -10, 0, 0]], .5)

  it('releases the corridor without a jump, then restores the complete pose and distance', () => {
    const pilot = new StreetPilot(path, .4)
    pilot.move(new Set(['KeyD']), 1)
    pilot.pose[3] = .2
    pilot.pose[4] = .3
    const initial = [...pilot.pose]
    expect(initial[0]).toBeCloseTo(.5)
    pilot.toggle()
    expect(pilot.pose).toEqual(initial)
    pilot.move(new Set(['KeyD', 'ShiftLeft']), 1)
    expect(pilot.pose[0]).toBeGreaterThan(5)
    pilot.pose[3] = 2
    pilot.pose[4] = -1
    pilot.toggle()
    expect(pilot.free).toBe(false)
    expect(pilot.pose).toEqual(initial)
    expect(pilot.s).toBe(4)
  })

  it('flies in local camera coordinates and changes height independently', () => {
    const pilot = new StreetPilot(path, 0, true)
    pilot.pose[3] = -Math.PI / 2
    pilot.pose[4] = Math.PI / 6
    pilot.move(new Set(['KeyW']), 1)
    expect(pilot.pose[0]).toBeCloseTo(1.6 * Math.cos(Math.PI / 6))
    expect(pilot.pose[1]).toBeCloseTo(2.3)
    expect(pilot.pose[2]).toBeCloseTo(0)
    pilot.move(new Set(['KeyQ']), 1)
    expect(pilot.pose[1]).toBeCloseTo(.7)
    pilot.move(new Set(['KeyE', 'ShiftRight']), 1)
    expect(pilot.pose[1]).toBeCloseTo(5.5)
    expect(pilot.s).toBe(0)
  })

  it('returns to the requested route point on seek or playback', () => {
    const pilot = new StreetPilot(path, .4, true)
    pilot.move(new Set(['KeyS', 'KeyE']), 5)
    pilot.seek(8)
    expect(pilot.free).toBe(false)
    expect(pilot.pose).toEqual([0, 2.3, -8, 0, 0])
    pilot.move(new Set(['KeyQ']), 1)
    expect(pilot.pose[1]).toBeCloseTo(2.3)
  })
})
