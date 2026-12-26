import { afterEach, expect, it, vi } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { StreetViewer } from '../StreetViewer'

vi.mock('three', async importOriginal => {
  const real = await importOriginal<typeof import('three')>()
  return {
    ...real,
    WebGLRenderer: class {
      domElement = document.createElement('canvas')
      setAnimationLoop() {}
      dispose() {}
    },
  }
})

vi.mock('@sparkjsdev/spark', async () => {
  const { Mesh, Object3D } = await import('three')
  return {
    SparkRenderer: class extends Mesh {
      constructor() { super() }
      defaultView = { dispose() {} }
    },
    SplatMesh: class extends Object3D { initialized = Promise.resolve(); dispose() {} },
  }
})

afterEach(() => {
  vi.unstubAllGlobals()
  history.replaceState({}, '', '/')
})

it('handles the free deep link, F, playback and the route slider', async () => {
  history.replaceState({}, '', '/?street=test&free=1&at=0.5&play=1')
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => ({
    route: [[0, 0, 0, 0, 0], [0, 0, -2, 0, 0]], halfWidth: .5,
    title: 'Test', names: ['a', 'b'], fov: 50,
    transform: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
  }) })))
  render(<StreetViewer slug="test" />)
  const button = screen.getByRole('button', { name: /Rotaya dön/ })
  await waitFor(() => expect(button).toBeEnabled())
  fireEvent.keyDown(window, { code: 'KeyF' })
  expect(button).toHaveTextContent('Serbest gez')
  fireEvent.click(button)
  expect(button).toHaveTextContent('Rotaya dön')
  fireEvent.click(screen.getByText('Rotayı izle'))
  expect(button).toHaveTextContent('Serbest gez')
  expect(screen.getByText('Duraklat')).toBeTruthy()
  fireEvent.click(button)
  expect(screen.getByText('Rotayı izle')).toBeTruthy()
  fireEvent.change(screen.getByRole('slider'), { target: { value: '.75' } })
  expect(button).toHaveTextContent('Serbest gez')
})
