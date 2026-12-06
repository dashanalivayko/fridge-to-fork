import { useEffect, useState } from 'react'
import { api, MEAL_RU, type Meal, type NormResponse, type Recipe, type RecipeDetails, type RecipesRequest,
  type RecipesResponse } from '../api'

export type Liked = Record<number, Recipe & { liked_at: number }>

interface Props {
  products: string[]
  staples: string[]
  exclude: string[]
  norm: NormResponse | null
  liked: Liked
  onLike: (r: Recipe) => void
  onAddProduct: (en: string, ru: string) => void
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)
const opt = (s: string) => (s.trim() ? Number(s) : null)

export function Macros({ r }: { r: Recipe }) {
  return (
    <div className="macros">
      <span className="kcal"><b>{Math.round(r.kcal)}</b> ккал</span>
      <span>Б {Math.round(r.protein_g)}</span>
      <span>Ж {Math.round(r.fat_g)}</span>
      <span>У {Math.round(r.carbs_g)}</span>
    </div>
  )
}

export function Heart({ on, onClick }: { on: boolean; onClick: () => void }) {
  return (
    <button className={`heart ${on ? 'on' : ''}`} aria-pressed={on} aria-label={on ? 'Убрать из понравившихся' : 'Понравилось'}
      onClick={(e) => { e.stopPropagation(); onClick() }}>
      <svg viewBox="0 0 24 24"><path d="M12 20s-7-4.35-7-10a4 4 0 0 1 7-2.65A4 4 0 0 1 19 10c0 5.65-7 10-7 10z" /></svg>
    </button>
  )
}

export function RecipeCard({ r, liked, onLike, onOpen }: { r: Recipe; liked: boolean; onLike: () => void; onOpen: () => void }) {
  return (
    <article className="recipe" onClick={onOpen} tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && onOpen()}>
      <div className="recipe-head">
        <h3>{cap(r.name)}</h3>
        <Heart on={liked} onClick={onLike} />
      </div>
      <div className="meta">
        <span>{r.minutes} мин</span>
        {r.rating != null && <span>★ {r.rating.toFixed(1)} <small>({r.n_ratings})</small></span>}
        <span>{r.n_ingredients} ингр.</span>
      </div>
      <Macros r={r} />
      <p className={r.missing.length ? 'missing' : 'ok'}>
        {r.missing.length ? <>Докупить: {r.missing.map((m) => m.ru).join(', ')}</> : 'Всё есть дома'}
      </p>
    </article>
  )
}

export function RecipesPanel({ products, staples, exclude, norm, liked, onLike, onAddProduct }: Props) {
  const [meal, setMeal] = useState<Meal | ''>('')
  const [maxMissing, setMaxMissing] = useState(2)
  const [maxMinutes, setMaxMinutes] = useState('')
  const [minProtein, setMinProtein] = useState('')
  const [maxKcal, setMaxKcal] = useState('')
  const [res, setRes] = useState<RecipesResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [open, setOpen] = useState<RecipeDetails | null>(null)

  const req: RecipesRequest = {
    products, staples, exclude,
    daily_kcal: norm?.daily_kcal ?? null,
    meal: meal || null,
    max_missing: maxMissing,
    max_minutes: opt(maxMinutes),
    min_protein_g: opt(minProtein),
    max_kcal: opt(maxKcal),
    top_k: 12,
  }
  const key = JSON.stringify(req)

  useEffect(() => {
    if (!products.length) return
    const t = setTimeout(async () => {
      setBusy(true)
      setError(null)
      try {
        setRes(await api.recipes(JSON.parse(key)))
      } catch (e) {
        setError((e as Error).message)
      } finally {
        setBusy(false)
      }
    }, 350)
    return () => clearTimeout(t)
  }, [key]) // eslint-disable-line react-hooks/exhaustive-deps

  const show = (id: number) => api.recipe(id, req).then(setOpen).catch((e) => setError((e as Error).message))

  return (
    <div>
      <div className="meal-pills">
        <button className={meal === '' ? 'on' : ''} onClick={() => setMeal('')}>Любое</button>
        {(Object.keys(MEAL_RU) as Meal[]).map((m) => (
          <button key={m} className={meal === m ? 'on' : ''} onClick={() => setMeal(m)}>{MEAL_RU[m]}</button>
        ))}
      </div>
      <div className="filters">
        <label>Докупить
          <select value={maxMissing} onChange={(e) => setMaxMissing(Number(e.target.value))}>
            <option value={0}>ничего</option>
            <option value={1}>до 1</option>
            <option value={2}>до 2</option>
            <option value={3}>до 3</option>
          </select>
        </label>
        <label>Время, мин<input type="number" min={5} placeholder="любое" value={maxMinutes} onChange={(e) => setMaxMinutes(e.target.value)} /></label>
        <label>Ккал до<input type="number" min={50} placeholder={meal && norm ? `${norm.meals[meal][1]}` : '—'} value={maxKcal} onChange={(e) => setMaxKcal(e.target.value)} /></label>
        <label>Белок от, г<input type="number" min={0} placeholder="—" value={minProtein} onChange={(e) => setMinProtein(e.target.value)} /></label>
      </div>
      {meal && !norm && <p className="muted small">Заполните профиль, чтобы рецепты подбирались под калории приёма пищи.</p>}
      {exclude.length > 0 && <p className="muted small">Без: {exclude.join(', ')} (из профиля)</p>}

      {!products.length && <p className="empty">Отметьте продукты в холодильнике — и здесь появятся рецепты.</p>}
      {error && <p className="error">{error}</p>}

      {res && products.length > 0 && (
        <>
          <p className={`summary ${busy ? 'stale' : ''}`}>
            Подходит <b>{res.n_candidates.toLocaleString('ru')}</b> · без покупок <b>{res.n_cook_now.toLocaleString('ru')}</b>
            {res.kcal_range && <> · {res.kcal_range[0] ? Math.round(res.kcal_range[0]) : 0}–{Math.round(res.kcal_range[1] ?? 0)} ккал</>}
          </p>
          {res.buy_one.length > 0 && (
            <div className="buy-one">
              <span className="muted small">Докупите одно — откроются новые рецепты:</span>
              <div>
                {res.buy_one.map((b) => (
                  <button key={b.item.en} className="pill" title="Добавить в холодильник" onClick={() => onAddProduct(b.item.en, b.item.ru)}>
                    {b.item.ru} <small>+{b.n_recipes}</small>
                  </button>
                ))}
              </div>
            </div>
          )}
          {res.recipes.length === 0 && <p className="empty">Ничего не нашлось. Разрешите докупить больше или ослабьте фильтры.</p>}
          <div className={`grid ${busy ? 'stale' : ''}`}>
            {res.recipes.map((r) => (
              <RecipeCard key={r.id} r={r} liked={!!liked[r.id]} onLike={() => onLike(r)} onOpen={() => show(r.id)} />
            ))}
          </div>
        </>
      )}

      {open && <RecipeModal r={open} liked={!!liked[open.id]} onLike={() => onLike(open)} onClose={() => setOpen(null)} />}
    </div>
  )
}

export function LikedList({ liked, onLike, products, staples }: { liked: Liked; onLike: (r: Recipe) => void; products: string[]; staples: string[] }) {
  const [open, setOpen] = useState<RecipeDetails | null>(null)
  const list = Object.values(liked).sort((a, b) => b.liked_at - a.liked_at)
  if (!list.length) return <p className="empty">Нажимайте ♥ на рецептах, которые понравились. Позже по ним будут рекомендации.</p>
  const show = (id: number) => api.recipe(id, { products, staples, exclude: [], max_missing: 5 }).then(setOpen)
  return (
    <>
      <div className="grid">
        {list.map((r) => <RecipeCard key={r.id} r={r} liked onLike={() => onLike(r)} onOpen={() => show(r.id)} />)}
      </div>
      {open && <RecipeModal r={open} liked={!!liked[open.id]} onLike={() => onLike(open)} onClose={() => setOpen(null)} />}
    </>
  )
}

function RecipeModal({ r, liked, onLike, onClose }: { r: RecipeDetails; liked: boolean; onLike: () => void; onClose: () => void }) {
  const missing = new Set(r.missing.map((m) => m.en))
  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', esc)
    return () => window.removeEventListener('keydown', esc)
  }, [onClose])

  return (
    <div className="overlay" onClick={onClose}>
      <div className="sheet" role="dialog" aria-modal="true" onClick={(e) => e.stopPropagation()}>
        <div className="grip" />
        <div className="sheet-head">
          <h2>{cap(r.name)}</h2>
          <Heart on={liked} onClick={onLike} />
          <button className="close" onClick={onClose} aria-label="Закрыть">×</button>
        </div>
        <div className="sheet-body">
          <div className="meta">
            <span>{r.minutes} мин</span>
            {r.rating != null && <span>★ {r.rating.toFixed(1)} ({r.n_ratings} оценок)</span>}
            <a href={`https://www.food.com/recipe/${r.id}`} target="_blank" rel="noreferrer">Food.com ↗</a>
          </div>
          <Macros r={r} />
          <p className="muted small">КБЖУ на порцию — из базы Food.com.</p>
          {r.description && <p className="desc">{r.description}</p>}
          <h3>Ингредиенты</h3>
          <ul className="ingredients">
            {r.ingredients.map((i) => (
              <li key={i.en} className={missing.has(i.en) ? 'missing' : ''}>
                {i.ru}{i.ru !== i.en && <small> · {i.en}</small>}
                {missing.has(i.en) && <em>докупить</em>}
              </li>
            ))}
          </ul>
          <h3>Шаги</h3>
          <p className="muted small">Оригинал на английском. По-русски перескажет Ассистент.</p>
          <ol className="steps">{r.steps.map((s, i) => <li key={i}>{s}</li>)}</ol>
        </div>
      </div>
    </div>
  )
}
