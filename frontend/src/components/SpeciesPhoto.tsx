import { useState } from 'react'
import { AudioLines, Bird, Bug, CloudRain, Fish, PawPrint, Shell, Sparkles, Turtle, type LucideIcon } from 'lucide-react'
import { mediaUrl, type CardPicture } from '../lib/api'
import { cx } from './ui'

const CLASS_ICON: Record<string, LucideIcon> = {
  Aves: Bird, Mammalia: PawPrint, Reptilia: Turtle, Amphibia: Turtle, Insecta: Bug, Actinopterygii: Fish, Elasmobranchii: Fish,
  Malacostraca: Shell, Bivalvia: Shell, Cephalopoda: Shell, Asteroidea: Shell, Scyphozoa: Shell,
}
type Kind = 'upload' | 'reference' | 'artwork'
export interface Look { name: string; cls?: string | null; noise?: boolean; novel?: boolean; sound?: boolean }

/** Drawn on the spot from the name, so there is always something to show. */
function Artwork({ name, cls, noise, novel, sound, className }: Look & { className: string }) {
  const seed = [...name].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7)
  const hue = noise ? 212 : novel ? 236 + (seed % 24) : 128 + (seed % 48)
  const sat = noise ? 16 : 36
  const Icon = noise ? CloudRain : novel ? Sparkles : sound ? AudioLines : CLASS_ICON[cls ?? ''] ?? PawPrint
  const wave = (y: number, k: number) => `M-10 ${y} C 20 ${y - 10 - ((seed >> k) % 12)}, 45 ${y + 12}, 70 ${y - 4} S 100 ${y + 6}, 112 ${y - 8}`
  return (
    <div role="img" aria-label={`Artwork for ${name}`} className={cx(className, 'relative flex shrink-0 items-center justify-center overflow-hidden rounded-lg border border-line text-white')}
      style={{ background: `linear-gradient(${120 + (seed % 60)}deg, hsl(${hue} ${sat}% 24%), hsl(${hue + 18} ${sat}% 44%))` }}>
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full" aria-hidden>
        {[24, 42, 60, 78, 94].map((y, i) => <path key={y} d={wave(y, i * 3)} fill="none" stroke="#fff" strokeOpacity={0.16} strokeWidth={1.2} />)}
      </svg>
      <Icon className="relative h-2/5 max-h-20 w-2/5" strokeWidth={1.6} />
    </div>
  )
}

/** The pictures of a card in order of preference. One that fails to load gives way to the next, ending in artwork. */
function usePicture(picture: CardPicture | null | undefined) {
  const [failed, setFailed] = useState<string[]>([])
  const options: { kind: Kind; url: string }[] = []
  if (picture?.upload) options.push({ kind: 'upload', url: mediaUrl(picture.upload.url) })
  if (picture?.reference) options.push({ kind: 'reference', url: picture.reference.bundled ? picture.reference.url : mediaUrl(picture.reference.url) })
  const shown = options.find((o) => !failed.includes(o.url))
  return { kind: shown?.kind ?? 'artwork' as Kind, url: shown?.url, onError: () => shown && setFailed((f) => [...f, shown.url]) }
}

function captionOf(kind: Kind, picture: CardPicture | null | undefined) {
  if (kind === 'upload') return { upload: 'Your photo', video: 'Your video', sample: 'Sample image' }[picture!.upload!.kind]
  return kind === 'reference' ? 'Reference photo' : 'Artwork'
}

/** Picture of an atlas card with a caption that says where it comes from. `credit` adds the photographer. */
export function CardPhoto({ picture, look, className = 'h-16 w-16', credit }: { picture: CardPicture | null | undefined; look: Look; className?: string; credit?: boolean }) {
  const { kind, url, onError } = usePicture(picture)
  const caption = captionOf(kind, picture)
  const ref = picture?.reference
  return (
    <figure className={credit ? 'w-full' : 'w-16 shrink-0'}>
      {url ? <img src={url} alt={look.name} loading="lazy" onError={onError} className={cx(className, 'shrink-0 rounded-lg border border-line object-cover')} />
        : <Artwork {...look} className={className} />}
      <figcaption className={credit ? 'mt-2 text-xs text-slate-500' : 'mt-1 text-center text-[10px] leading-tight text-slate-500'}>
        {!credit ? caption : kind === 'upload' ? `${caption} from observation ${picture!.upload!.observation_id}`
          : kind === 'artwork' ? 'Artwork drawn by WildWatch, not a photo of this detection'
            : <>Reference photo, not from your detection · {ref?.credit}{ref?.page && <> · <a className="font-medium text-forest-700 hover:underline" href={ref.page} target="_blank" rel="noreferrer">{ref.source}</a></>}</>}
      </figcaption>
    </figure>
  )
}

/** Small picture without a caption, for lists. The tooltip says where it comes from. */
export function CardThumb({ picture, look, className = 'h-8 w-8' }: { picture: CardPicture | null | undefined; look: Look; className?: string }) {
  const { kind, url, onError } = usePicture(picture)
  const caption = captionOf(kind, picture)
  return (
    <span title={caption} className="shrink-0">
      {url ? <img src={url} alt={`${look.name}, ${caption.toLowerCase()}`} loading="lazy" onError={onError} className={cx(className, 'rounded-lg border border-line object-cover')} />
        : <Artwork {...look} className={className} />}
    </span>
  )
}

/** Bundled Wikimedia Commons photo for a reference species (public/species/<id>.jpg), or artwork. */
export function SpeciesPhoto({ id, alt, className = 'h-14 w-14' }: { id: string; alt: string; className?: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) return <Artwork name={alt} className={className} />
  return <img src={`/species/${id}.jpg`} alt={alt} loading="lazy" onError={() => setFailed(true)} className={cx(className, 'shrink-0 rounded-lg border border-line object-cover')} />
}
