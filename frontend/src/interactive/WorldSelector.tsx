import { useEffect, useState } from 'react'

export interface WorldEntry {
  slug: string
  displayName: string
  plyUrl: string
  colliderJsonUrl: string
  street?: boolean
}

interface Props {
  value: string | null
  onChange: (entry: WorldEntry | null) => void
}

export async function listStreets(): Promise<WorldEntry[]> {
  const response = await fetch('/worlds/_index/output/streets.json', { cache: 'no-store' })
  if (!response.ok) return []
  const entries: { slug: string, title: string }[] = await response.json()
  return entries.filter(e => /^[a-zA-Z0-9_-]+$/.test(e.slug)).map(({ slug, title }) => ({
    slug, displayName: title, street: true,
    plyUrl: '/worlds/' + slug + '/output/world/street.ply',
    colliderJsonUrl: '/worlds/' + slug + '/output/world/street.json',
  }))
}

// Real-quality entries from the project's static 3DGS pipeline come first;
// the early single-image LucidDreamer fixtures are kept below for comparison.
const FIXTURE_WORLDS: WorldEntry[] = [
  {
    slug: 'garden',
    displayName: 'Garden (Mip-NeRF360, Colab SOTA)',
    plyUrl: '/worlds/garden/output/world/0-world.ply',
    colliderJsonUrl: '/worlds/garden/output/world/0-world-collider.json',
  },
  {
    slug: 'myroom',
    displayName: 'My Room (static 3DGS, Colab)',
    plyUrl: '/worlds/myroom/output/world/0-world.ply',
    colliderJsonUrl: '/worlds/myroom/output/world/0-world-collider.json',
  },
  {
    slug: 'myroom-v2',
    displayName: 'My Room v2 (static 3DGS)',
    plyUrl: '/worlds/myroom-v2/output/world/0-world.ply',
    colliderJsonUrl: '/worlds/myroom-v2/output/world/0-world-collider.json',
  },
  {
    slug: 'banana-demo',
    displayName: 'Banana Demo (static 3DGS)',
    plyUrl: '/worlds/banana-demo/output/world/0-world.ply',
    colliderJsonUrl: '/worlds/banana-demo/output/world/0-world-collider.json',
  },
  {
    slug: 'fixture-a-render',
    displayName: 'Fixture A (single-image, low quality)',
    plyUrl: '/worlds/fixture-a-render/output/world/0-world.ply',
    colliderJsonUrl: '/worlds/fixture-a-render/output/world/0-world-collider.json',
  },
  {
    slug: 'fixture-b-empty-photo',
    displayName: 'Fixture B (single-image, low quality)',
    plyUrl: '/worlds/fixture-b-empty-photo/output/world/0-world.ply',
    colliderJsonUrl: '/worlds/fixture-b-empty-photo/output/world/0-world-collider.json',
  },
  {
    slug: 'fixture-c-photo-with-objects',
    displayName: 'Fixture C (single-image, low quality)',
    plyUrl: '/worlds/fixture-c-photo-with-objects/output/world/0-world.ply',
    colliderJsonUrl: '/worlds/fixture-c-photo-with-objects/output/world/0-world-collider.json',
  },
]

// Probe each world's collider JSON (cheap ~400 B HEAD request) to detect
// which worlds have files on disk. Accepts an injectable fetchFn for testing.
export async function probeWorldAvailability(
  worlds: WorldEntry[],
  fetchFn: (url: string) => Promise<Pick<Response, 'ok'>> = (url) =>
    fetch(url, { method: 'HEAD' }),
): Promise<Record<string, boolean>> {
  const pairs = await Promise.all(
    worlds.map(async (w) => {
      try {
        const r = await fetchFn(w.colliderJsonUrl)
        return [w.slug, r.ok] as const
      } catch {
        return [w.slug, false] as const
      }
    }),
  )
  return Object.fromEntries(pairs)
}

// WorldSelector renders just the <select> — positioning is handled by the
// parent (InteractivePage) so both the selector and the fly-mode toggle can
// share a single top-right flex row without double absolute positioning.
export function WorldSelector({ value, onChange }: Props) {
  const [streets, setStreets] = useState<WorldEntry[]>([])
  const [availability, setAvailability] = useState<Record<string, boolean>>({})
  const [probesDone, setProbesDone] = useState(false)

  useEffect(() => {
    let cancelled = false
    const refresh = () => {
      listStreets().then(data => {
        if (!cancelled) setStreets(prev => JSON.stringify(prev) === JSON.stringify(data) ? prev : data)
      }).catch(() => {})
    }
    refresh()
    const timer = window.setInterval(refresh, 5000)
    window.addEventListener('focus', refresh)
    probeWorldAvailability(FIXTURE_WORLDS).then((result) => {
      if (!cancelled) {
        setAvailability(result)
        setProbesDone(true)
      }
    })
    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener('focus', refresh)
    }
  }, [])

  return (
    <select
      data-testid="world-selector"
      value={value ?? ''}
      onChange={(e) => {
        const slug = e.target.value
        onChange(slug ? ([...streets, ...FIXTURE_WORLDS].find((w) => w.slug === slug) ?? null) : null)
      }}
      style={{ padding: '4px 8px', background: '#222', color: '#eee', border: '1px solid #444' }}
    >
      <option value="">— built-in test room —</option>
      {streets.length > 0 && <optgroup label="Sokaklar">
        {streets.map(w => <option key={w.slug} value={w.slug}>{w.displayName}</option>)}
      </optgroup>}
      {FIXTURE_WORLDS.filter(w => !streets.some(s => s.slug === w.slug)).map((w) => {
        const available = !probesDone || (availability[w.slug] ?? true)
        return (
          <option key={w.slug} value={w.slug} disabled={!available}>
            {w.displayName}{!available ? ' (files missing)' : ''}
          </option>
        )
      })}
    </select>
  )
}
