import type { Meal, NormResponse, Recipe } from './api'

/** One cooked dish in the food diary. Calories and macros are per portion × portions, from Food.com. */
export interface Entry {
  id: string
  meal: Meal
  recipe_id: number
  name: string
  title_ru?: string | null
  portions: number
  kcal: number
  protein_g: number
  fat_g: number
  carbs_g: number
  at: number
}

export type Diary = Record<string, Entry[]>      // 'YYYY-MM-DD' -> entries

export const MEALS: Meal[] = ['breakfast', 'lunch', 'dinner', 'snack']
export const MEAL_SHARE: Record<Meal, number> = { breakfast: 0.25, lunch: 0.35, dinner: 0.3, snack: 0.1 }

export function today(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`
}

/** Which meal it is now: before 11 breakfast, before 16 lunch, before 21 dinner, otherwise a snack. */
export function mealNow(d = new Date()): Meal {
  const h = d.getHours()
  return h < 11 ? 'breakfast' : h < 16 ? 'lunch' : h < 21 ? 'dinner' : 'snack'
}

export function makeEntry(r: Recipe, meal: Meal, portions: number, title_ru?: string | null): Entry {
  return {
    id: `${Date.now()}-${r.id}`, meal, recipe_id: r.id, name: r.name, title_ru, portions,
    kcal: r.kcal * portions, protein_g: r.protein_g * portions, fat_g: r.fat_g * portions,
    carbs_g: r.carbs_g * portions, at: Date.now(),
  }
}

export interface DayTotals {
  kcal: number
  protein_g: number
  fat_g: number
  carbs_g: number
  meals: Meal[]                 // meals with at least one entry
  byMeal: Record<Meal, Entry[]>
}

export function totals(entries: Entry[]): DayTotals {
  const byMeal = { breakfast: [], lunch: [], dinner: [], snack: [] } as Record<Meal, Entry[]>
  const t = { kcal: 0, protein_g: 0, fat_g: 0, carbs_g: 0 }
  for (const e of entries) {
    byMeal[e.meal].push(e)
    t.kcal += e.kcal
    t.protein_g += e.protein_g
    t.fat_g += e.fat_g
    t.carbs_g += e.carbs_g
  }
  return { ...t, byMeal, meals: MEALS.filter((m) => byMeal[m].length) }
}

/** Same rule as backend meal_window(): what is left of the norm is split between this meal and the open ones. */
export function mealTarget(norm: NormResponse, day: DayTotals, meal: Meal): number {
  const left = norm.daily_kcal - day.kcal
  const open = MEALS.filter((m) => m === meal || !day.meals.includes(m))
  return Math.max(0, (left * MEAL_SHARE[meal]) / open.reduce((s, m) => s + MEAL_SHARE[m], 0))
}
