import { useEffect, useState } from 'react'
import { api, MEAL_RU, type Meal, type NormResponse, type Recipe } from '../api'
import { MEALS, mealTarget, type DayTotals } from '../diary'

interface Props {
  norm: NormResponse | null
  day: DayTotals
  products: string[]
  staples: string[]
  exclude: string[]
  onRemove: (id: string) => void
  onPickMeal: (m: Meal) => void
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

function Ring({ value, max }: { value: number; max: number }) {
  const r = 52
  const c = 2 * Math.PI * r
  const share = Math.min(1, max ? value / max : 0)
  const over = value > max
  return (
    <svg className="ring" viewBox="0 0 120 120" aria-hidden>
      <circle cx="60" cy="60" r={r} className="track" />
      <circle cx="60" cy="60" r={r} className={`value ${over ? 'over' : ''}`} strokeDasharray={`${share * c} ${c}`} />
    </svg>
  )
}

function Bar({ label, value, max }: { label: string; value: number; max: number }) {
  return (
    <div className="bar">
      <div className="bar-head"><span>{label}</span><span>{Math.round(value)} / {Math.round(max)} г</span></div>
      <div className="bar-track"><div style={{ width: `${Math.min(100, (value / max) * 100)}%` }} /></div>
    </div>
  )
}

export function TodayCard({ norm, day, products, staples, exclude, onRemove, onPickMeal }: Props) {
  const open = MEALS.filter((m) => !day.meals.includes(m))
  const [ideas, setIdeas] = useState<Partial<Record<Meal, Recipe[]>>>({})
  const key = JSON.stringify([products, staples, exclude, norm?.daily_kcal, Math.round(day.kcal), day.meals])

  // two ideas for every meal not eaten yet, already within the calories left
  useEffect(() => {
    if (!norm || !products.length) return
    let alive = true
    Promise.all(open.map((m) => api.recipes({
      products, staples, exclude, meal: m, daily_kcal: norm.daily_kcal, max_missing: 1, top_k: 2,
      eaten_kcal: Math.round(day.kcal), eaten_meals: day.meals,
    }).then((r) => [m, r.recipes] as const).catch(() => [m, []] as const)))
      .then((list) => { if (alive) setIdeas(Object.fromEntries(list)) })
    return () => { alive = false }
  }, [key]) // eslint-disable-line react-hooks/exhaustive-deps

  const left = norm ? Math.round(norm.daily_kcal - day.kcal) : null

  return (
    <section className="card today">
      <h2>Сегодня</h2>
      {norm ? (
        <div className="today-top">
          <div className="ring-box">
            <Ring value={day.kcal} max={norm.daily_kcal} />
            <div className="ring-text">
              <b>{Math.abs(left ?? 0)}</b>
              <span>{(left ?? 0) >= 0 ? 'ккал осталось' : 'ккал сверх нормы'}</span>
            </div>
          </div>
          <div className="bars">
            <p className="muted small">Съедено {Math.round(day.kcal)} из {norm.daily_kcal} ккал</p>
            <Bar label="Белки" value={day.protein_g} max={norm.protein_g} />
            <Bar label="Жиры" value={day.fat_g} max={norm.fat_g} />
            <Bar label="Углеводы" value={day.carbs_g} max={norm.carbs_g} />
          </div>
        </div>
      ) : (
        <p className="muted small">Заполните профиль ниже — посчитаю, сколько калорий осталось на день.</p>
      )}

      <ul className="diary">
        {MEALS.map((m) => {
          const entries = day.byMeal[m]
          const target = norm ? Math.round(mealTarget(norm, day, m)) : null
          return (
            <li key={m}>
              <div className="diary-head">
                <b>{MEAL_RU[m]}</b>
                {entries.length > 0
                  ? <span>{Math.round(entries.reduce((s, e) => s + e.kcal, 0))} ккал</span>
                  : target !== null && <span className="muted">≈ {target} ккал</span>}
              </div>
              {entries.map((e) => (
                <div key={e.id} className="entry">
                  <span>{e.title_ru ?? cap(e.name)}{e.portions !== 1 && <small> × {e.portions}</small>}</span>
                  <span className="muted">{Math.round(e.kcal)}</span>
                  <button className="link" aria-label="Удалить запись" onClick={() => onRemove(e.id)}>×</button>
                </div>
              ))}
              {entries.length === 0 && (
                <div className="ideas">
                  {(ideas[m] ?? []).map((r) => (
                    <button key={r.id} className="idea" onClick={() => onPickMeal(m)}>
                      <span>{cap(r.name)}</span><small>{Math.round(r.kcal)} ккал</small>
                    </button>
                  ))}
                  <button className="link" onClick={() => onPickMeal(m)}>Подобрать {MEAL_RU[m].toLowerCase()} →</button>
                </div>
              )}
            </li>
          )
        })}
      </ul>
      {!products.length && <p className="muted small">Отметьте продукты в холодильнике — здесь появятся идеи на остальные приёмы пищи.</p>}
    </section>
  )
}
