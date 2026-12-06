import { useState } from 'react'
import { EMOJI, SHELVES, type Have } from '../catalog'

interface Props {
  names: Record<string, string>              // class key -> Russian name
  have: Record<string, Have>
  onToggle: (key: string) => void
  onCamera: () => void
  onCabinet: () => void
  cabinetCount: number
}

export function Kitchen({ names, have, onToggle, onCamera, onCabinet, cabinetCount }: Props) {
  const [open, setOpen] = useState(false)
  const [cabinetAjar, setCabinetAjar] = useState(false)
  const inFridge = Object.keys(have).length
  const extras = Object.values(have).filter((h) => !names[h.key])

  function openCabinet() {
    setCabinetAjar(true)
    setTimeout(() => { onCabinet(); setCabinetAjar(false) }, 450)
  }

  return (
    <div className="kitchen">
      <div className={`fridge ${open ? 'open' : ''}`}>
        <div className="fridge-top" />
        <div className="fridge-body">
          <div className="interior" aria-hidden={!open}>
            <div className="lamp" />
            {SHELVES.map((s) => (
              <div className="shelf" key={s.title}>
                <span className="shelf-title">{s.title}</span>
                <div className="shelf-row">
                  {s.keys.filter((k) => names[k]).map((k) => {
                    const h = have[k]
                    return (
                      <button key={k} className={`item ${h ? 'have' : ''}`} onClick={() => onToggle(k)}
                        tabIndex={open ? 0 : -1} aria-pressed={!!h}
                        title={h?.source === 'photo' ? `Найдено на фото (${Math.round((h.confidence ?? 0) * 100)}%)` : undefined}>
                        <span className="emoji">{EMOJI[k] ?? <span className="letter">{names[k][0]}</span>}</span>
                        <span className="label">{names[k]}</span>
                        {h?.source === 'photo' && <span className="badge" aria-label="с фото">◉</span>}
                      </button>
                    )
                  })}
                </div>
              </div>
            ))}
            {extras.length > 0 && (
              <div className="shelf">
                <span className="shelf-title">Добавлено вручную</span>
                <div className="shelf-row">
                  {extras.map((h) => (
                    <button key={h.key} className="item have" onClick={() => onToggle(h.key)} tabIndex={open ? 0 : -1}>
                      <span className="emoji"><span className="letter">{h.name_ru[0]}</span></span>
                      <span className="label">{h.name_ru}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {(['left', 'right'] as const).map((side) => (
            <div key={side} className={`door ${side}`} onClick={() => !open && setOpen(true)}>
              <div className="face front">
                <div className="handle" />
                {side === 'left' && (
                  <div className="magnet">
                    <b>{inFridge}</b>
                    <span>{inFridge === 1 ? 'продукт' : inFridge >= 2 && inFridge <= 4 ? 'продукта' : 'продуктов'}</span>
                  </div>
                )}
                {side === 'right' && !open && <div className="hint">Нажмите,<br />чтобы открыть</div>}
              </div>
              <div className="face back"><div className="bin" /><div className="bin" /><div className="bin" /></div>
            </div>
          ))}
        </div>
        <div className="fridge-feet"><span /><span /></div>

        <button className="camera" onClick={onCamera} aria-label="Сфотографировать холодильник">
          <svg viewBox="0 0 24 24"><path d="M9 4h6l1.5 2H20a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h3.5z" /><circle cx="12" cy="12.5" r="3.5" /></svg>
        </button>
        {open && <button className="close-doors" onClick={() => setOpen(false)}>Закрыть</button>}
      </div>

      <div className="side">
        <button className={`cabinet ${cabinetAjar ? 'ajar' : ''}`} onClick={openCabinet} aria-label="Открыть кухонный шкафчик">
          <div className="cab-door l"><span className="knob" /></div>
          <div className="cab-door r"><span className="knob" /></div>
          <span className="cab-count">{cabinetCount}</span>
        </button>
        <span className="side-caption">Шкафчик</span>
        <div className="counter">
          <div className="jar" /><div className="jar tall" /><div className="pot" />
        </div>
      </div>
    </div>
  )
}
