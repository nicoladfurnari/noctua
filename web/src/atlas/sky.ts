// When a target can be photographed from the observing site, and how much integration it wants.
// Low-precision formulas (Sun to ~0.01 deg, Moon phase to a few %), plenty for "which months, how many hours".

import type { AtlasObject } from "./format"

export type Site = { name: string; lat: number; lon: number }
export const SITE_DEFAULT: Site = { name: "Rieti, Italia", lat: 42.404, lon: 12.857 }

const RAD = Math.PI / 180
const jdOf = (t: number) => t / 86400000 + 2440587.5

function sunRaDec(jd: number): [number, number] {
  const n = jd - 2451545
  const L = 280.46 + 0.9856474 * n
  const g = (357.528 + 0.9856003 * n) * RAD
  const lam = (L + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * RAD
  const eps = (23.439 - 4e-7 * n) * RAD
  return [Math.atan2(Math.cos(eps) * Math.sin(lam), Math.cos(lam)) / RAD, Math.asin(Math.sin(eps) * Math.sin(lam)) / RAD]
}

const lstOf = (jd: number, lon: number) => 280.46061837 + 360.98564736629 * (jd - 2451545) + lon

function altitude(ra: number, dec: number, lat: number, lst: number) {
  const h = (lst - ra) * RAD
  const s = Math.sin(lat * RAD) * Math.sin(dec * RAD) + Math.cos(lat * RAD) * Math.cos(dec * RAD) * Math.cos(h)
  return Math.asin(Math.max(-1, Math.min(1, s))) / RAD
}

/** illuminated fraction of the Moon (0..1) at time t */
export function moonLit(t: number) {
  const P = 29.530588853
  const age = (((jdOf(t) - 2451550.1) % P) + P) % P
  return (1 - Math.cos((2 * Math.PI * age) / P)) / 2
}

export const MIN_ALT = 30 // degrees: lower than this the sky is thick and the gradients strong


/** the Moon, low precision (~1-2 deg, no parallax): enough to know whether it is up */
function moonRaDec(jd: number): [number, number] {
  const d = jd - 2451545
  const L = 218.316 + 13.176396 * d
  const M = (134.963 + 13.064993 * d) * RAD
  const F = (93.272 + 13.22935 * d) * RAD
  const lon = (L + 6.289 * Math.sin(M)) * RAD
  const lat = 5.128 * Math.sin(F) * RAD
  const eps = 23.439 * RAD
  const x = Math.cos(lat) * Math.cos(lon)
  const y = Math.cos(eps) * Math.cos(lat) * Math.sin(lon) - Math.sin(eps) * Math.sin(lat)
  const z = Math.sin(eps) * Math.cos(lat) * Math.sin(lon) + Math.cos(eps) * Math.sin(lat)
  return [((Math.atan2(y, x) / RAD) % 360 + 360) % 360, Math.asin(z) / RAD]
}

const STEP = 10 * 60000

/** the dark part of one night, worked out once and shared by every object: the moments (every 10 minutes) of
 *  astronomical night, their local sidereal time and whether the Moon is up then */
export type NightSky = { day: Date; t: number[]; lst: number[]; moonUp: boolean[]; moon: number; dark: number }

/** the night that starts at local noon of `day` (a Date in the browser's time zone) */
export function nightSky(site: Site, day: Date): NightSky {
  const t0 = new Date(day.getFullYear(), day.getMonth(), day.getDate(), 12).getTime()
  const t: number[] = []
  const lst: number[] = []
  const moonUp: boolean[] = []
  for (let x = t0; x < t0 + 86400000; x += STEP) {
    const jd = jdOf(x)
    const l = lstOf(jd, site.lon)
    const [sra, sdec] = sunRaDec(jd)
    if (altitude(sra, sdec, site.lat, l) > -18) continue
    const [mra, mdec] = moonRaDec(jd)
    t.push(x)
    lst.push(l)
    moonUp.push(altitude(mra, mdec, site.lat, l) > 0)
  }
  const moon = moonLit(t0 + 12 * 3600000)
  return { day, t, lst, moonUp, moon, dark: (t.length * STEP) / 3600000 }
}

export type Night = {
  /** hours of astronomical night (Sun below -18 deg) */
  dark: number
  /** hours of astronomical night with the target above MIN_ALT */
  good: number
  /** of those, hours with the Moon below the horizon (or a thin crescent) */
  moonless: number
  /** first and last good moment (ms), when good > 0 */
  from?: number
  to?: number
  /** time of the highest point during the night, and that altitude */
  best?: number
  bestAlt: number
}

export function nightOf(o: { ra: number; dec: number }, site: Site, ns: NightSky): Night {
  let good = 0
  let moonless = 0
  let from: number | undefined
  let to: number | undefined
  let best: number | undefined
  let bestAlt = -90
  const thin = ns.moon < 0.15
  for (let i = 0; i < ns.t.length; i++) {
    const a = altitude(o.ra, o.dec, site.lat, ns.lst[i])
    if (a > bestAlt) [bestAlt, best] = [a, ns.t[i]]
    if (a >= MIN_ALT) {
      good += STEP
      if (thin || !ns.moonUp[i]) moonless += STEP
      from ??= ns.t[i]
      to = ns.t[i]
    }
  }
  return { dark: ns.dark, good: good / 3600000, moonless: moonless / 3600000, from, to, best, bestAlt }
}

export function night(o: { ra: number; dec: number }, site: Site, day: Date): Night {
  return nightOf(o, site, nightSky(site, day))
}

export const MONTHS = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"]

export type Visibility = {
  /** highest altitude it ever reaches from the site */
  culmination: number
  /** good hours per night, on the 15th of each month of this year */
  months: number[]
  /** indices of the best months (at least 75% of the best one), [] when it never gets above MIN_ALT at night */
  bestMonths: number[]
  tonight: Night
  moon: number
}

export function visibility(o: { ra: number; dec: number }, site: Site, now = new Date()): Visibility {
  const y = now.getFullYear()
  const months = MONTHS.map((_, m) => night(o, site, new Date(y, m, 15)).good)
  const top = Math.max(...months)
  const ok = months.map((h) => top > 0.4 && h >= top * 0.75)
  // a single month in between two good ones counts too (June: short nights, but the season goes on)
  const bestMonths = ok.map((v, m) => (v || (ok[(m + 11) % 12] && ok[(m + 1) % 12]) ? m : -1)).filter((m) => m >= 0)
  let culmination = 90 - Math.abs(site.lat - o.dec)
  if (culmination > 90) culmination = 180 - culmination
  return { culmination, months, bestMonths, tonight: night(o, site, now), moon: moonLit(now.getTime()) }
}

/** "ottobre – dicembre", "dicembre – febbraio", "marzo, giugno – luglio" */
export function monthRange(ms: number[]): string {
  if (!ms.length) return ""
  const set = new Set(ms)
  // runs of consecutive months, wrapping around the year
  const start = ms.find((m) => !set.has((m + 11) % 12))
  if (start === undefined) return "tutto l'anno"
  const runs: [number, number][] = []
  for (let k = 0, m = start; k < 12; k++, m = (m + 1) % 12) {
    if (!set.has(m)) continue
    if (runs.length && (runs[runs.length - 1][1] + 1) % 12 === m) runs[runs.length - 1][1] = m
    else runs.push([m, m])
  }
  return runs.map(([a, b]) => (a === b ? MONTHS[a] : `${MONTHS[a]} – ${MONTHS[b]}`)).join(", ")
}

export const fmtClock = (t?: number) => (t === undefined ? "—" : new Date(t).toLocaleTimeString("it-IT", { hour: "2-digit", minute: "2-digit" }))
export const fmtHours = (h: number) => `${h.toLocaleString("it-IT", { maximumFractionDigits: 1 })} h`

// ------------------------------------------------------------------ how much integration

export type Advice = {
  /** hours for a good result, and for a very good one */
  good: number
  great: number
  tips: string[]
}

// hours for a good result with a small refractor and a cooled camera, from a moderately dark sky
const BASE: Record<string, number> = { galaxy: 8, globular: 2, cluster: 1, nebula: 5, dark: 10, remnant: 8, planetary: 3, star: 1, other: 4 }
// typical surface brightness (mag/arcsec^2) behind those hours, for the kinds whose catalogue magnitude is reliable
const SB_REF: Record<string, number> = { galaxy: 22, globular: 21, planetary: 19 }

const nice = (h: number) => (h < 2 ? Math.round(h * 2) / 2 : h < 10 ? Math.round(h) : Math.round(h / 5) * 5)

export function advice(o: AtlasObject): Advice {
  const kind = o.kind in BASE ? o.kind : "other"
  let h = BASE[kind]
  const tips: string[] = []
  const maj = o.size_arcmin ?? 0
  const min = o.size2_arcmin ?? maj
  let sb: number | null = null
  if (o.mag != null && maj > 0 && SB_REF[kind] !== undefined) {
    sb = o.mag + 2.5 * Math.log10((Math.PI / 4) * maj * min * 3600)
    h *= Math.min(2.5, Math.max(0.5, Math.pow(10, 0.4 * 0.6 * (sb - SB_REF[kind]))))
  }
  const reflection = o.type === "RfN"
  if (reflection) h = 6
  const good = Math.max(1, nice(h))
  const great = nice(Math.max(good * 2.5, good + 2))

  if (kind === "nebula" && !reflection)
    tips.push("Nebulosa a emissione: con un filtro duale Hα/OIII (o in banda stretta con la mono) si fa anche da cielo di città e con la Luna.")
  if (reflection) tips.push("Nebulosa a riflessione: banda larga, niente filtri a banda stretta; serve cielo buio e senza Luna.")
  if (kind === "remnant") tips.push("Resto di supernova: Hα e OIII deboli, conviene la banda stretta e tanto tempo sull'OIII.")
  if (kind === "galaxy") tips.push("Galassia: banda larga (colore senza filtri o LRGB), cielo buio e senza Luna; il filtro duale non aiuta.")
  if (kind === "galaxy" && o.mag != null && o.mag < 7) tips.push("Nucleo molto luminoso: aggiungi pose corte per non bruciarlo (HDR).")
  if (kind === "globular") tips.push("Ammasso globulare: pose brevi (60–120 s) per non saturare il centro; conta più il seeing del tempo totale.")
  if (kind === "cluster") tips.push("Ammasso aperto: bastano poche ore; pose brevi per tenere i colori delle stelle.")
  if (kind === "planetary") tips.push("Nebulosa planetaria: piccola e luminosa; Hα e OIII aiutano, pose brevi se il seeing è buono.")
  if (kind === "dark") tips.push("Nebulosa oscura: cielo molto buio e niente Luna; il segnale è debole, servono tante ore.")
  if (sb !== null && sb > 23) tips.push(`Luminosità superficiale bassa (${sb.toFixed(1)} mag/″²): più tempo del solito.`)
  if (maj > 0 && maj < 8) tips.push(`Piccolo (${maj.toFixed(maj < 3 ? 1 : 0)}′): serve focale lunga (800 mm o più) o un forte ritaglio.`)
  if (maj > 100) tips.push(`Grande (${(maj / 60).toFixed(1)}°): focale corta (400 mm o meno) o un mosaico.`)
  return { good, great, tips }
}

// ------------------------------------------------------------------ what to photograph on a given night

/** subjects that suffer from moonlight: shot in broadband, so only the hours without the Moon count */
export const wantsDarkSky = (o: AtlasObject) => o.kind === "galaxy" || o.kind === "dark" || o.type === "RfN"

// ------------------------------------------------------------------ "Stanotte": full frame, fast lenses up to 135 mm

/** reference kit of the "Stanotte" list: full frame (36 x 24 mm) with fast primes up to 135 mm */
export const LENS_STEPS = [14, 20, 24, 28, 35, 50, 85, 105, 135]
const SENSOR_SHORT_MM = 24
/** the list is split in three bands of suggested focal length: under 20 mm, 20 to 80 mm, over 80 mm */
export const FOCAL_BANDS: [number, number] = [20, 80]
/** fast lenses (f/1.4-2.8) on full frame: about half the hours of the small refractor behind `advice` */
export const FAST_LENS = 0.5

/** the longest lens that fits the target whole, with some sky around it (1.6x), on the short side of the sensor;
 *  the note says when even the longest lens leaves it small in the frame */
export function focalFor(sizeArcmin: number | null | undefined): { mm: number; note: string } {
  const lo = LENS_STEPS[0]
  const hi = LENS_STEPS[LENS_STEPS.length - 1]
  if (!sizeArcmin || sizeArcmin <= 0) return { mm: hi, note: "" }
  const deg = sizeArcmin / 60
  const f = SENSOR_SHORT_MM / 2 / Math.tan(((deg * 1.6) / 2) * RAD)
  if (f <= lo) return { mm: lo, note: "mosaico" }
  const fit = LENS_STEPS.filter((z) => z <= Math.min(f, hi))
  const mm = fit.length ? fit[fit.length - 1] : lo
  const frac = deg / ((2 * Math.atan(SENSOR_SHORT_MM / 2 / mm)) / RAD)
  return { mm, note: frac < 0.04 ? "molto piccolo" : frac < 0.12 ? "piccolo: ritaglia" : "" }
}
export const focalBand = (mm: number) => (mm < FOCAL_BANDS[0] ? 0 : mm <= FOCAL_BANDS[1] ? 1 : 2)

// Wide fields that the catalogue (single objects, nearly all under a degree) does not have: without them nothing
// would be left under 80 mm. [name, detail, RA hours, Dec J2000, side to fit in degrees, kind, hours with a fast
// lens, spoiled by the Moon]
const WIDE: [string, string, number, number, number, string, number, boolean][] = [
  ["Orione", "costellazione intera e Anello di Barnard", 5.57, -1.0, 16, "nebula", 2, true],
  ["Cintura e Spada di Orione", "M42, Testa di Cavallo, Fiamma", 5.6, -3.0, 6, "nebula", 1.5, true],
  ["Anello di Lambda Orionis", "attorno a Meissa (Sh2-264)", 5.58, 9.9, 10, "nebula", 3, true],
  ["Pleiadi e California", "M45 e NGC 1499 nello stesso campo", 3.92, 30.3, 14, "nebula", 2, true],
  ["Pleiadi e Iadi", "il Toro con Aldebaran", 4.12, 20.0, 13, "cluster", 1, true],
  ["Nubi oscure del Toro", "polveri fra Pleiadi e Auriga", 4.5, 26.0, 12, "dark", 4, true],
  ["Doppio Ammasso, Cuore e Anima", "fra Perseo e Cassiopea", 2.6, 59.6, 7, "nebula", 2, true],
  ["Via Lattea di Cassiopea e Perseo", "", 1.85, 60.0, 28, "milkyway", 1.5, true],
  ["Auriga", "M36, M37, M38 e Stella Fiammeggiante", 5.57, 34.2, 8, "cluster", 1.5, true],
  ["Rosetta e Albero di Natale", "Unicorno: NGC 2237, NGC 2264, Cono", 6.61, 7.4, 7, "nebula", 2, true],
  ["Andromeda e Triangolo", "M31 e M33 nello stesso campo", 1.13, 36.0, 16, "galaxy", 1.5, true],
  ["Cigno", "Nord America, Sadr e Velo", 20.67, 38.5, 16, "nebula", 2, true],
  ["Ammasso di Alfa Persei", "Melotte 20", 3.45, 49.9, 5, "cluster", 0.5, false],
  ["Ammasso della Chioma", "Melotte 111", 12.37, 26.0, 6, "cluster", 0.5, false],
  ["Via Lattea invernale", "Gemelli, Orione, Unicorno", 6.33, 8.0, 40, "milkyway", 1.5, true],
  ["Via Lattea estiva", "Cigno, Aquila, Scudo", 19.5, 15.0, 45, "milkyway", 1.5, true],
  ["Scudo e Aquila", "la nube stellare dello Scudo", 18.75, -3.0, 20, "milkyway", 1.5, true],
]
const WIDE_HOURS = new Map(WIDE.map((w) => ["wf:" + w[0], w[6]]))
const WIDE_DARK = new Set(WIDE.filter((w) => w[7]).map((w) => "wf:" + w[0]))
export const WIDE_FIELDS: AtlasObject[] = WIDE.map(([name, common, ra, dec, side, kind]) => ({
  id: "wf:" + name, name, names: [name], common, type: "campo", kind, ra: ra * 15, dec, l: 0, b: 0, ly: 0,
  known: false, xyz: [0, 0, 0], size_arcmin: side * 60, size2_arcmin: side * 60, mag: null, captured: false,
}))
/** a wide field of the list, not an object of the atlas (nothing to open or fly to) */
export const isWide = (o: AtlasObject) => o.id.startsWith("wf:")

/** for the list (full frame without filters): the Moon spoils everything faint, emission nebulae included;
 *  clusters and planetaries (small and bright) cope */
const moonSpoils = (o: AtlasObject) =>
  isWide(o) ? WIDE_DARK.has(o.id) : wantsDarkSky(o) || o.kind === "nebula" || o.kind === "remnant"

export type Pick = {
  o: AtlasObject
  n: Night
  /** hours that count on that night: above MIN_ALT in the dark, without the Moon for what the Moon spoils */
  usable: number
  /** hours for a good result with a fast lens (advice x FAST_LENS; wide fields: their own) */
  need: number
  moonHurts: boolean
  /** red: spoiled by the Moon, and that night the hours without it are not enough (better avoided) */
  moonBad: boolean
  /** suggested lens (full frame, fast primes up to 135 mm), its note and its band (0, 1, 2) */
  focal: number
  focalNote: string
  band: number
  /** the best stretch of that night: the hours it needs (or all it has) around its highest point */
  win: [number, number] | null
  score: number
}

/** the hours the target needs (or all it has) centred on its highest point, kept inside the time it is above
 *  MIN_ALT in the dark: the lowest airmass, the least gradient */
export function bestWindow(n: Night, hours: number): [number, number] | null {
  if (n.from === undefined || n.to === undefined || n.best === undefined) return null
  const end = n.to + STEP
  const len = Math.min(hours * 3600000, end - n.from)
  const a = Math.max(n.from, Math.min(n.best - len / 2, end - len))
  return [a, a + len]
}

/** every target in the sky on the night of `day` (dark, above MIN_ALT for at least an hour and a half), wide
 *  fields included, best first. Ranked by the usable hours, how high the object gets (less sky to look through)
 *  and whether it is still to do; the ones the Moon spoils that night come out red (moonBad), not hidden. */
export function bestTargets(objects: AtlasObject[], site: Site, day: Date): { picks: Pick[]; sky: NightSky } {
  const sky = nightSky(site, day)
  const picks: Pick[] = []
  for (const o of [...objects, ...WIDE_FIELDS]) {
    if (o.kind === "star" || o.kind === "other") continue
    const n = nightOf(o, site, sky)
    if (n.good < 1.5) continue
    const dark = moonSpoils(o)
    const usable = dark ? n.moonless : n.good
    const need = isWide(o) ? WIDE_HOURS.get(o.id) ?? 2 : Math.max(0.5, nice(advice(o).good * FAST_LENS))
    const moonBad = dark && usable < Math.min(1.5, need)
    const { mm, note } = focalFor(o.size_arcmin)
    const height = 0.5 + 0.5 * Math.sin(Math.max(MIN_ALT, n.bestAlt) * RAD)
    // a night that covers what the target needs counts fully; more hours than that add little
    const cover = Math.min(usable, need) + 0.25 * Math.max(0, usable - need)
    const score = cover * height * (o.captured ? 0.55 : 1)
    picks.push({
      o, n, usable, need, moonHurts: dark && n.moonless < n.good - 0.4, moonBad,
      focal: mm, focalNote: note, band: focalBand(mm),
      win: bestWindow(n, Math.min(need, moonBad ? n.good : usable)), score,
    })
  }
  picks.sort((a, b) => b.score - a.score)
  return { picks, sky }
}
