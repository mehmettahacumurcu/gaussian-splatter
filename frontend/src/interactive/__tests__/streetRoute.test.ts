import { describe, it, expect } from 'vitest'
import { StreetRoute } from '../streetRoute'

describe('sloping street corridor', () => {
  const path = new StreetRoute([[11.5, 1.6, 0, 0, 0], [11.5, 2.85, -25, 0, 0],
    [11.5, 4.1, -50, .1, .25]], 1)

  it('follows 5% grade and does not snap back to the origin', () => {
    expect(path.sample(0)).toEqual([11.5, 1.6, 0, 0, 0])
    expect(path.length).toBe(50)
    for (let i = 1; i <= 500; i++) {
      const step = path.constrain(11.5, -i / 10, (i - 1) / 10, .1)
      expect(step.y).toBeCloseTo(1.6 + .005 * i)
      expect(step.z).toBeCloseTo(-i / 10)
    }
    expect(path.sample(37.5)[3]).toBeCloseTo(.05)
  })

  it('limits lateral movement and clamps both ends', () => {
    expect(path.constrain(13, -10, 10, .1).x).toBeCloseTo(12.5)
    expect(path.constrain(9, -10, 10, .1).x).toBeCloseTo(10.5)
    expect(path.constrain(11, .4, 0, .5).z).toBeCloseTo(0)
    expect(path.constrain(12, -51, 50, 1).z).toBeCloseTo(-50)
  })

  it('avoids jumping to a nearby branch after a hairpin turn', () => {
    const turns = new StreetRoute([[0, 0, 0, 0, 0], [0, 0, -20, 0, 0],
      [1, 2, -20, 0, 0], [1, 2, 0, 0, 0]], .6)
    expect(turns.constrain(.6, -1, 1, .1).y).toEqual(0)
    expect(turns.constrain(.4, -1, 40, .1).y).toEqual(2)
  })
})
