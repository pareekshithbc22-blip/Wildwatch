import { useEffect, useState } from 'react'
import { api, type SpeciesList } from './api'

let cache: SpeciesList | null = null
let pending: Promise<SpeciesList> | null = null

export function useSpecies() {
  const [data, setData] = useState<SpeciesList | null>(cache)
  useEffect(() => {
    if (cache) return
    pending ??= api.species()
    pending.then((d) => { cache = d; setData(d) }).catch(() => { pending = null })
  }, [])
  const names: Record<string, string> = {}
  data?.species.forEach((s) => { names[s.id] = s.common })
  return { species: data?.species ?? [], habitats: data?.habitats ?? [], names }
}
