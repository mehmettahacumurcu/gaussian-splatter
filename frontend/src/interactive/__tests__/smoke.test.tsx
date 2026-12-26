import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

describe('InteractivePage module smoke', () => {
  it('exports the InteractivePage component', async () => {
    const mod = await import('../InteractivePage')
    expect(typeof mod.InteractivePage).toBe('function')
  })
})

describe('WorldSelector', () => {
  it('discovers exported streets and keeps the built-in option', async () => {
    const { WorldSelector } = await import('../WorldSelector')
    const select = vi.fn()
    let catalog = [{ slug: 'trial', title: 'Trial' }]
    vi.stubGlobal('fetch', vi.fn(async () => ({
      ok: true, json: async () => catalog,
    })))
    try {
      render(<WorldSelector value={null} onChange={select} />)
      const selector = screen.getByTestId('world-selector') as HTMLSelectElement
      expect(await screen.findByRole('option', { name: 'Trial' })).toBeTruthy()
      expect(selector.options[0].value).toBe('')
      fireEvent.change(selector, { target: { value: 'trial' } })
      expect(select).toHaveBeenCalledWith(expect.objectContaining({ slug: 'trial', street: true }))
      catalog = [...catalog, { slug: 'trial-B', title: 'Second walk' }]
      fireEvent.focus(window)
      expect(await screen.findByRole('option', { name: 'Second walk' })).toBeTruthy()
    } finally {
      vi.unstubAllGlobals()
    }
  })
})
