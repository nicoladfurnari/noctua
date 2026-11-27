import * as React from "react"
import { Check, ChevronLeft, ChevronRight, MapPin, Moon } from "lucide-react"

import { cn } from "@/lib/utils"

import { KIND_COLOR, KIND_IT, type AtlasObject } from "./format"
import { SiteEditor } from "./Plan"
import { bestTargets, FOCAL_BANDS, fmtClock, fmtHours, isWide, LENS_STEPS, MIN_ALT, type Pick, type Site } from "./sky"

const KINDS: [key: string, label: string, test: (o: AtlasObject) => boolean][] = [
  ["all", "Tutti", () => true],
  ["neb", "Nebulose", (o) => ["nebula", "remnant", "planetary", "dark"].includes(o.kind)],
  ["gal", "Galassie", (o) => o.kind === "galaxy"],
  ["clu", "Ammassi", (o) => o.kind === "cluster" || o.kind === "globular"],
  ["mw", "Via Lattea", (o) => o.kind === "milkyway"],
]
// the list in three bands of suggested focal length (full frame, fast lenses up to 135 mm)
const BANDS = [`Sotto ${FOCAL_BANDS[0]} mm`, `Da ${FOCAL_BANDS[0]} a ${FOCAL_BANDS[1]} mm`, `Oltre ${FOCAL_BANDS[1]} mm`]
const GOOD = "#4fd08a"
const BAD = "#ff6b5e"

const SORTS: [key: string, label: string, cmp: (a: Pick, b: Pick) => number][] = [
  ["score", "Consigliati", (a, b) => b.score - a.score],
  ["usable", "Più ore utili", (a, b) => b.usable - a.usable || b.score - a.score],
  ["need", "Meno ore che servono", (a, b) => a.need - b.need || b.score - a.score],
  ["time", "Per orario migliore", (a, b) => (a.win?.[0] ?? Infinity) - (b.win?.[0] ?? Infinity)],
]
// the colours of the dots, in the order of the legend
const LEGEND = ["nebula", "remnant", "planetary", "galaxy", "cluster", "globular", "dark"]

const iso = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`
const sameDay = (a: Date, b: Date) => iso(a) === iso(b)

/** "Stanotte": the targets worth shooting on a night from the observing site, best first, with the hours
 *  they offer that night and the hours a good result needs */
export function Tonight({
  objects,
  site,
  onSite,
  day,
  onDay,
  selected,
  onPick,
  onFly,
  onHover,
}: {
  objects: AtlasObject[]
  site: Site
  onSite: (s: Site) => Promise<void>
  day: Date
  onDay: (d: Date) => void
  selected: string | null
  onPick: (id: string) => void
  onFly: (id: string) => void
  onHover: (id: string | null) => void
}) {
  const [kind, setKind] = React.useState("all")
  const [todo, setTodo] = React.useState(false)
  const [sort, setSort] = React.useState("score")
  const [editing, setEditing] = React.useState(false)
  const { picks, sky } = React.useMemo(() => bestTargets(objects, site, day), [objects, site, day])
  const test = KINDS.find(([k]) => k === kind)![2]
  const cmp = SORTS.find(([k]) => k === sort)![2]
  const shown = picks.filter((p) => test(p.o) && (!todo || !p.o.captured)).sort(cmp)
  const today = sameDay(day, new Date())
  const move = (n: number) => onDay(new Date(day.getFullYear(), day.getMonth(), day.getDate() + n))

  const row = (p: Pick) => (
    <button
      key={p.o.id}
      type="button"
      onClick={() => !isWide(p.o) && onPick(p.o.id)}
      onDoubleClick={() => !isWide(p.o) && onFly(p.o.id)}
      onMouseEnter={() => !isWide(p.o) && onHover(p.o.id)}
      onMouseLeave={() => onHover(null)}
      title={isWide(p.o) ? "Zona di grande campo: non è un oggetto dell'atlante" : undefined}
      className={cn(
        "atlas-row tw:flex tw:w-full tw:items-start tw:gap-2.5 tw:border-0 tw:border-b tw:border-border tw:bg-transparent tw:px-3 tw:py-2 tw:text-left tw:text-foreground tw:transition-colors tw:hover:bg-accent/60",
        p.o.id === selected && "tw:bg-accent"
      )}
    >
      <i className="tw:mt-1.5 tw:ml-1 tw:inline-block tw:size-2 tw:shrink-0 tw:rounded-full" style={{ background: KIND_COLOR[p.o.kind] ?? KIND_COLOR.other }} title={KIND_IT[p.o.kind]} />
      <span className="tw:min-w-0 tw:flex-1">
        <span className="tw:flex tw:items-center tw:gap-1.5 tw:text-[13px] tw:font-medium">
          <span className="tw:truncate" style={p.o.captured ? undefined : { color: p.moonBad ? BAD : GOOD }}>
            {p.moonBad && <Moon className="tw:mr-1 tw:inline tw:size-3 tw:align-[-1px]" aria-label="con la Luna" />}
            {p.o.name}
            {p.o.common && <span className="tw:ml-1.5 tw:font-normal tw:text-muted-foreground">{p.o.common}</span>}
          </span>
          {p.o.captured && <Check className="tw:size-3.5 tw:shrink-0 tw:text-muted-foreground" aria-label="già fotografato" />}
        </span>
        <span className="tw:block tw:font-mono tw:text-[11.5px] tw:text-muted-foreground tw:tabular-nums">
          {p.moonBad ? (
            <span style={{ color: BAD }}>con la Luna meglio evitare</span>
          ) : (
            <>
              <span className="tw:text-foreground">{fmtHours(p.usable)}</span> utili
            </>
          )}{" "}
          · servono ~{fmtHours(p.need)}
          {p.moonBad && ` · senza Luna ${fmtHours(p.usable)}`}
        </span>
        {p.win && (
          <span className="tw:block tw:text-[11.5px]" title="Le ore che servono (o tutte quelle che ha) attorno al punto più alto: meno atmosfera e meno gradiente">
            <span className="tw:text-muted-foreground">meglio </span>
            <span className="tw:font-mono tw:tabular-nums" style={{ color: "#f0a640" }}>
              {fmtClock(p.win[0])}–{fmtClock(p.win[1])}
            </span>
            <span className="tw:text-muted-foreground">
              {" "}· più alto alle {fmtClock(p.n.best)} ({Math.round(p.n.bestAlt)}°)
            </span>
          </span>
        )}
        <span className="tw:block tw:truncate tw:text-[11px] tw:text-muted-foreground">
          sopra {MIN_ALT}° {fmtClock(p.n.from)}–{fmtClock(p.n.to === undefined ? undefined : p.n.to + 600000)}
          {" "}· {p.focal} mm{p.focalNote && ` (${p.focalNote})`}
          {p.moonHurts && !p.moonBad && " · senza Luna solo le ore utili"}
        </span>
      </span>
    </button>
  )

  return (
    <div className="tw:flex tw:min-h-0 tw:flex-1 tw:flex-col">
      <div className="tw:mx-2 tw:mb-1.5 tw:grid tw:gap-1.5">
        <div className="tw:flex tw:items-center tw:gap-1">
          <button type="button" className="atlas-x tw:rounded tw:border-0 tw:bg-transparent tw:p-1 tw:text-muted-foreground tw:hover:text-foreground" title="Notte prima" onClick={() => move(-1)}>
            <ChevronLeft className="tw:size-4" />
          </button>
          <input
            type="date"
            value={iso(day)}
            onChange={(e) => {
              const [y, m, d] = e.target.value.split("-").map(Number)
              if (y && m && d) onDay(new Date(y, m - 1, d))
            }}
            className="atlas-input tw:h-7 tw:min-w-0 tw:flex-1 tw:rounded-md tw:border tw:border-input tw:bg-transparent tw:px-2 tw:text-[12.5px] tw:text-foreground"
            title="La notte che comincia la sera di questo giorno"
          />
          <button type="button" className="atlas-x tw:rounded tw:border-0 tw:bg-transparent tw:p-1 tw:text-muted-foreground tw:hover:text-foreground" title="Notte dopo" onClick={() => move(1)}>
            <ChevronRight className="tw:size-4" />
          </button>
          {!today && (
            <button type="button" className="atlas-x tw:rounded tw:border-0 tw:bg-transparent tw:px-1 tw:text-[11.5px] tw:text-muted-foreground tw:hover:text-foreground" onClick={() => onDay(new Date())}>
              oggi
            </button>
          )}
        </div>
        <div className="tw:flex tw:items-center tw:justify-between tw:gap-2 tw:text-[11.5px] tw:text-muted-foreground">
          <button type="button" className="atlas-x tw:inline-flex tw:min-w-0 tw:items-center tw:gap-1 tw:rounded tw:border-0 tw:bg-transparent tw:p-0 tw:text-muted-foreground tw:hover:text-foreground" title="Cambia il luogo di osservazione" onClick={() => setEditing((v) => !v)}>
            <MapPin className="tw:size-3.5 tw:shrink-0" />
            <span className="tw:truncate">{site.name}</span>
          </button>
          <span className="tw:inline-flex tw:shrink-0 tw:items-center tw:gap-1 tw:font-mono tw:tabular-nums" title="Notte astronomica (Sole sotto -18°) e Luna">
            {sky.t.length ? `${fmtClock(sky.t[0])}–${fmtClock(sky.t[sky.t.length - 1] + 600000)}` : "niente buio"}
            <Moon className="tw:ml-1 tw:size-3" />
            {Math.round(sky.moon * 100)}%
          </span>
        </div>
        {editing && <SiteEditor site={site} onSave={onSite} onClose={() => setEditing(false)} />}
        <div className="tw:flex tw:flex-wrap tw:items-center tw:gap-1">
          {KINDS.map(([k, label]) => (
            <button
              key={k}
              type="button"
              onClick={() => setKind(k)}
              className={cn(
                "atlas-btn tw:rounded-full tw:border tw:border-input tw:bg-transparent tw:px-2 tw:py-0.5 tw:text-[11.5px] tw:text-muted-foreground",
                kind === k && "tw:border-foreground/40 tw:bg-accent tw:text-foreground"
              )}
            >
              {label}
            </button>
          ))}
          <label className="tw:ml-auto tw:inline-flex tw:cursor-pointer tw:items-center tw:gap-1 tw:text-[11.5px] tw:text-muted-foreground" title="Nascondi quelli che hai già fotografato">
            <input type="checkbox" checked={todo} onChange={(e) => setTodo(e.target.checked)} className="tw:size-3" />
            da fare
          </label>
        </div>
        <div className="tw:flex tw:items-center tw:gap-1.5 tw:text-[11.5px] tw:text-muted-foreground">
          <span>Ordina</span>
          <select
            value={sort}
            onChange={(e) => setSort(e.target.value)}
            className="atlas-input tw:h-7 tw:min-w-0 tw:flex-1 tw:rounded-md tw:border tw:border-input tw:bg-background tw:px-1.5 tw:text-[12px] tw:text-foreground"
          >
            {SORTS.map(([k, label]) => (
              <option key={k} value={k}>
                {label}
              </option>
            ))}
          </select>
        </div>
        <div className="tw:flex tw:flex-wrap tw:gap-x-2.5 tw:gap-y-0.5 tw:text-[10.5px] tw:text-muted-foreground">
          <span style={{ color: GOOD }}>verde: buono stanotte</span>
          <span style={{ color: BAD }}>rosso: con la Luna meglio evitare</span>
          <span title="Focale consigliata e ore che servono sono per una full frame con obiettivi luminosi (f/1,4-2,8); la scheda dell'oggetto le dà per un piccolo rifrattore">
            full frame, obiettivi fino a {LENS_STEPS[LENS_STEPS.length - 1]} mm
          </span>
        </div>
        <div className="tw:flex tw:flex-wrap tw:gap-x-2.5 tw:gap-y-0.5 tw:text-[10.5px] tw:text-muted-foreground" title="Il pallino colorato indica il tipo di oggetto">
          {LEGEND.map((k) => (
            <span key={k} className="tw:inline-flex tw:items-center tw:gap-1">
              <i className="tw:inline-block tw:size-1.5 tw:rounded-full" style={{ background: KIND_COLOR[k] }} />
              {KIND_IT[k]}
            </span>
          ))}
        </div>
      </div>
      <div className="tw:min-h-0 tw:flex-1 tw:overflow-y-auto tw:border-t">
        {sky.t.length > 0 && shown.length > 0 && BANDS.map((title, b) => {
          const list = shown.filter((p) => p.band === b)
          return (
            <div key={b}>
              <div className="tw:sticky tw:top-0 tw:z-10 tw:border-b tw:border-border tw:bg-background tw:px-3 tw:py-1 tw:text-[10.5px] tw:font-medium tw:tracking-wider tw:text-muted-foreground tw:uppercase">
                {title} <span className="tw:font-normal tw:normal-case">· {list.length}</span>
              </div>
              {list.map(row)}
              {!list.length && (
                <p className="tw:m-0 tw:px-3 tw:py-2 tw:text-[11.5px] tw:text-muted-foreground">
                  {sky.moon >= 0.4 && b < 2 ? `Con la Luna al ${Math.round(sky.moon * 100)}% i campi larghi non rendono: guarda le notti con meno Luna.` : "Niente per queste focali."}
                </p>
              )}
            </div>
          )
        })}
        {!shown.length && (
          <p className="tw:m-0 tw:px-3 tw:py-4 tw:text-[12.5px] tw:leading-relaxed tw:text-muted-foreground">
            {sky.t.length ? `Nessun oggetto di questo tipo resta sopra ${MIN_ALT}° per almeno un'ora e mezza di buio quella notte.` : "Quella notte non fa mai buio astronomico da qui."}
          </p>
        )}
      </div>
    </div>
  )
}
