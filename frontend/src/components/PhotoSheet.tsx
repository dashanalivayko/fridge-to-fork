import { useEffect, useRef, useState } from 'react'
import { api, type Mode, type RecognizeResponse } from '../api'
import { Sheet } from './Sheet'

const UNSURE = 0.4
const HINT: Record<Mode, string> = {
  fridge: 'Откройте холодильник и снимите полки целиком, при хорошем свете.',
  table: 'Выложите продукты на стол, чтобы они не перекрывали друг друга, и снимите сверху.',
}

interface Props {
  onClose: () => void
  onApply: (r: RecognizeResponse, keys: string[]) => void
}

export function PhotoSheet({ onClose, onApply }: Props) {
  const [mode, setMode] = useState<Mode>('fridge')
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState<string | null>(null)
  const [res, setRes] = useState<RecognizeResponse | null>(null)
  const [picked, setPicked] = useState<Set<string>>(new Set())
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [hover, setHover] = useState<string | null>(null)
  const input = useRef<HTMLInputElement>(null)

  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url)
  }, [url])

  async function run(f: File, m: Mode) {
    setBusy(true)
    setError(null)
    try {
      const r = await api.recognize(f, m)
      setRes(r)
      setPicked(new Set(r.products.filter((p) => (p.confidence ?? 1) >= UNSURE).map((p) => p.key))) // unsure ones: user decides
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function pick(f?: File) {
    if (!f) return
    setUrl(URL.createObjectURL(f))
    setFile(f)
    run(f, mode)
  }

  function toggle(k: string) {
    const s = new Set(picked)
    if (s.has(k)) s.delete(k)
    else s.add(k)
    setPicked(s)
  }

  const footer = res && (
    <button className="primary wide" disabled={!picked.size} onClick={() => onApply(res, [...picked])}>
      Положить в холодильник ({picked.size})
    </button>
  )

  return (
    <Sheet title="Загрузить свой холодильник" onClose={onClose} footer={footer}>
      <div className="segmented">
        {(['fridge', 'table'] as Mode[]).map((m) => (
          <button key={m} className={mode === m ? 'on' : ''} onClick={() => { setMode(m); if (file) run(file, m) }}>
            {m === 'fridge' ? 'Холодильник' : 'Продукты на столе'}
          </button>
        ))}
      </div>
      <p className="muted small">{HINT[mode]}</p>

      <div className={`drop ${url ? 'has-image' : ''}`} onClick={() => input.current?.click()}
        onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files[0]) }}>
        {url ? (
          <div className="photo">
            <img src={url} alt="Ваше фото" />
            {res && (
              <svg viewBox={`0 0 ${res.width} ${res.height}`} preserveAspectRatio="none">
                {res.detections.map((d, i) => {
                  const [x1, y1, x2, y2] = d.box
                  const sw = Math.max(res.width, res.height) / 250
                  const off = !picked.has(d.label) || (hover !== null && hover !== d.label)
                  return (
                    <g key={i} className={off ? 'dim' : ''}>
                      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} strokeWidth={sw} />
                      <text x={x1 + sw} y={y1 + sw * 7} fontSize={sw * 6}>{d.label_ru}</text>
                    </g>
                  )
                })}
              </svg>
            )}
            {busy && <div className="photo-busy">Ищу продукты…</div>}
          </div>
        ) : (
          <div className="drop-empty">
            <svg viewBox="0 0 24 24"><path d="M9 4h6l1.5 2H20a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h3.5z" /><circle cx="12" cy="12.5" r="3.5" /></svg>
            <strong>Сделать или выбрать фото</strong>
            <span>можно перетащить файл сюда</span>
          </div>
        )}
        <input ref={input} type="file" accept="image/*,.heic" hidden onChange={(e) => { pick(e.target.files?.[0]); e.target.value = '' }} />
      </div>
      {error && <p className="error">{error}</p>}

      {res && !busy && (
        res.products.length ? (
          <>
            <p className="muted small">Нашла {res.products.length}. Проверьте: снимите отметку, если модель ошиблась; в чём она не уверена — отметьте сами.</p>
            <ul className="found">
              {res.products.map((p) => (
                <li key={p.key} onMouseEnter={() => setHover(p.key)} onMouseLeave={() => setHover(null)}>
                  <label className="check">
                    <input type="checkbox" checked={picked.has(p.key)} onChange={() => toggle(p.key)} />
                    <span>{p.name_ru}{(p.count ?? 1) > 1 && <small> ×{p.count}</small>}</span>
                    <small className={(p.confidence ?? 1) < UNSURE ? 'unsure-text' : 'muted'}>
                      {Math.round((p.confidence ?? 0) * 100)}%{(p.confidence ?? 1) < UNSURE && ' · не уверена'}
                    </small>
                  </label>
                </li>
              ))}
            </ul>
          </>
        ) : <p className="muted">Ничего не нашлось. Отметьте продукты вручную на полках.</p>
      )}
      <p className="muted small">Модель знает 55 видов продуктов и не распознаёт готовые блюда. Упаковки (масло, сметану, сливки) часто пропускает — их лучше отметить вручную.</p>
    </Sheet>
  )
}
