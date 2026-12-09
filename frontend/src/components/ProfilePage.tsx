import { useState, type ReactNode } from 'react'
import { MEAL_RU, type Meal, type NormResponse, type Profile } from '../api'
import { EMPTY_PROFILE, type UserProfile } from '../profile'

const ACTIVITY: Record<Profile['activity'], string> = {
  minimal: 'Почти без движения',
  light: 'Лёгкая · 1–3 тренировки в неделю',
  moderate: 'Средняя · 3–5 тренировок',
  high: 'Высокая · 6–7 тренировок',
  extreme: 'Очень высокая · спорт и физическая работа',
}
const GOAL: Record<Profile['goal'], string> = { lose: 'Похудеть', keep: 'Держать вес', gain: 'Набрать' }

interface Props {
  profile: UserProfile | null
  onSave: (p: UserProfile | null) => void
  norm: NormResponse | null
  children?: ReactNode            // the day's diary, shown under the greeting
}

export function ProfilePage({ profile, onSave, norm, children }: Props) {
  const [d, setD] = useState<UserProfile>(profile ?? EMPTY_PROFILE)
  const [ex, setEx] = useState('')
  const set = <K extends keyof UserProfile>(k: K, v: UserProfile[K]) => {
    const next = { ...d, [k]: v }
    setD(next)
    if (profile) onSave(next)   // once saved, edits apply at once
  }
  const num = (k: 'age' | 'weight_kg' | 'height_cm') => (e: React.ChangeEvent<HTMLInputElement>) => {
    const v = Number(e.target.value)
    if (v > 0) set(k, v)
  }
  function addExclude() {
    const v = ex.trim().toLowerCase()
    if (v && !d.exclude.includes(v)) set('exclude', [...d.exclude, v])
    setEx('')
  }

  return (
    <div className="page">
      <div className="hello">
        <div className="avatar">{(d.name || '?')[0].toUpperCase()}</div>
        <div>
          <h1>{d.name ? `Привет, ${d.name}!` : 'Профиль'}</h1>
          <p className="muted">Норма калорий, дневник и что приготовить дальше</p>
        </div>
      </div>

      {children}

      {norm && (
        <section className="card norm-card">
          <div className="norm-main"><b>{norm.daily_kcal}</b><span>ккал в день</span></div>
          <div className="norm-macros">
            <div><b>{norm.protein_g}</b><span>белки, г</span></div>
            <div><b>{norm.fat_g}</b><span>жиры, г</span></div>
            <div><b>{norm.carbs_g}</b><span>углеводы, г</span></div>
          </div>
          <ul className="meals">
            {(Object.keys(MEAL_RU) as Meal[]).map((m) => (
              <li key={m}><span>{MEAL_RU[m]}</span><b>{norm.meals[m][0]}–{norm.meals[m][1]} ккал</b></li>
            ))}
          </ul>
          <p className="muted small">Формула Миффлина — Сан-Жеора × активность × цель. БЖУ — ориентир 25/30/45 % калорий.</p>
        </section>
      )}

      <section className="card form">
        <label className="wide">Как вас зовут<input value={d.name} onChange={(e) => set('name', e.target.value)} placeholder="Имя" /></label>
        <label>Пол
          <select value={d.sex} onChange={(e) => set('sex', e.target.value as Profile['sex'])}>
            <option value="female">Женский</option>
            <option value="male">Мужской</option>
          </select>
        </label>
        <label>Возраст<input type="number" min={10} max={100} defaultValue={d.age} onChange={num('age')} /></label>
        <label>Вес, кг<input type="number" min={30} max={250} defaultValue={d.weight_kg} onChange={num('weight_kg')} /></label>
        <label>Рост, см<input type="number" min={120} max={230} defaultValue={d.height_cm} onChange={num('height_cm')} /></label>
        <label className="wide">Активность
          <select value={d.activity} onChange={(e) => set('activity', e.target.value as Profile['activity'])}>
            {Object.entries(ACTIVITY).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <div className="wide">
          <span className="label-text">Цель</span>
          <div className="segmented">
            {(Object.keys(GOAL) as Profile['goal'][]).map((g) => (
              <button key={g} className={d.goal === g ? 'on' : ''} onClick={() => set('goal', g)}>{GOAL[g]}</button>
            ))}
          </div>
        </div>
        <div className="wide">
          <span className="label-text">Не ем / аллергия</span>
          <ul className="chips">
            {d.exclude.map((x) => (
              <li key={x} className="chip">{x}<button aria-label={`Убрать ${x}`} onClick={() => set('exclude', d.exclude.filter((y) => y !== x))}>×</button></li>
            ))}
          </ul>
          <form className="add" onSubmit={(e) => { e.preventDefault(); addExclude() }}>
            <input value={ex} onChange={(e) => setEx(e.target.value)} placeholder="например, грибы" />
            <button type="submit" disabled={!ex.trim()}>Добавить</button>
          </form>
        </div>
        {!profile
          ? <button className="primary wide" onClick={() => onSave(d)}>Сохранить и рассчитать норму</button>
          : <button className="link wide" onClick={() => { onSave(null); setD(EMPTY_PROFILE) }}>Удалить профиль</button>}
        <p className="muted small wide">Данные хранятся только в этом браузере.</p>
      </section>
    </div>
  )
}
