import type { PantryItem } from '../api'
import { Sheet } from './Sheet'

interface Props {
  items: PantryItem[]                  // most used first
  staples: string[]
  onChange: (s: string[]) => void
  onClose: () => void
}

const TOP = 10

export function CabinetSheet({ items, staples, onChange, onClose }: Props) {
  const has = new Set(staples)
  const toggle = (k: string) => onChange(has.has(k) ? staples.filter((s) => s !== k) : [...staples, k])
  const top = items.slice(0, TOP)
  const rest = [...items.slice(TOP)].sort((a, b) => a.name_ru.localeCompare(b.name_ru, 'ru'))

  return (
    <Sheet title="Кухонный шкафчик" onClose={onClose}
      footer={<button className="primary wide" onClick={onClose}>Готово · отмечено {staples.length}</button>}>
      <p className="muted small">Отметьте, что у вас есть. Эти продукты не попадут в список покупок.</p>
      <h3>Чаще всего нужны в рецептах</h3>
      <div className="top-grid">
        {top.map((p) => (
          <button key={p.key} className={`tile ${has.has(p.key) ? 'have' : ''}`} onClick={() => toggle(p.key)} aria-pressed={has.has(p.key)}>
            <span className="tick">{has.has(p.key) ? '✓' : ''}</span>
            <b>{p.name_ru}</b>
            <small>в {p.n_recipes.toLocaleString('ru')} рецептах</small>
          </button>
        ))}
      </div>
      <div className="row-between">
        <h3>Всё остальное</h3>
        <span>
          <button className="link" onClick={() => onChange(items.map((p) => p.key))}>Отметить всё</button>{' · '}
          <button className="link" onClick={() => onChange([])}>Снять</button>
        </span>
      </div>
      <ul className="checklist">
        {rest.map((p) => (
          <li key={p.key}>
            <label className="check">
              <input type="checkbox" checked={has.has(p.key)} onChange={() => toggle(p.key)} />
              <span>{p.name_ru}</span>
            </label>
          </li>
        ))}
      </ul>
    </Sheet>
  )
}
