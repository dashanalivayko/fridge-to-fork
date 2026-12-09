import { useState } from 'react'
import { MEAL_RU, type Meal, type Recipe } from '../api'
import { makeEntry, MEALS, type Entry } from '../diary'

interface Props {
  recipe: Recipe
  titleRu?: string | null
  defaultMeal: Meal
  onCook: (e: Entry) => void
}

export function CookButton({ recipe, titleRu, defaultMeal, onCook }: Props) {
  const [open, setOpen] = useState(false)
  const [meal, setMeal] = useState<Meal>(defaultMeal)
  const [portions, setPortions] = useState(1)
  const [done, setDone] = useState<Meal | null>(null)

  if (done) {
    return (
      <div className="cook done">
        ✓ Записано: {MEAL_RU[done].toLowerCase()}, {Math.round(recipe.kcal * portions)} ккал
        <button className="link" onClick={() => { setDone(null); setOpen(true) }}>ещё раз</button>
      </div>
    )
  }
  if (!open) {
    return <button className="primary cook-btn" onClick={() => setOpen(true)}>Готовим!</button>
  }
  return (
    <div className="cook">
      <span className="muted small">Куда записать</span>
      <div className="meal-pills">
        {MEALS.map((m) => (
          <button key={m} className={meal === m ? 'on' : ''} onClick={() => setMeal(m)}>{MEAL_RU[m]}</button>
        ))}
      </div>
      <div className="cook-row">
        <div className="stepper" aria-label="Порций">
          <button onClick={() => setPortions(Math.max(0.5, portions - 0.5))} aria-label="Меньше">−</button>
          <span>{portions} порц.</span>
          <button onClick={() => setPortions(Math.min(4, portions + 0.5))} aria-label="Больше">+</button>
        </div>
        <button className="primary" onClick={() => { onCook(makeEntry(recipe, meal, portions, titleRu)); setDone(meal); setOpen(false) }}>
          Записать · {Math.round(recipe.kcal * portions)} ккал
        </button>
      </div>
    </div>
  )
}
