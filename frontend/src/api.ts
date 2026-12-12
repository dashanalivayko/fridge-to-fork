// Types mirror backend/app/schemas.py
const BASE = import.meta.env.VITE_API_URL ?? '/api'

export type Mode = 'fridge' | 'table'
export type Meal = 'breakfast' | 'lunch' | 'dinner' | 'snack'

export interface Detection {
  label: string
  label_ru: string
  confidence: number
  box: [number, number, number, number]
}

export interface Product {
  key: string
  name_ru: string
  confidence?: number | null
  count?: number
  manual?: boolean
}

export interface RecognizeResponse {
  width: number
  height: number
  mode: Mode
  threshold: number
  detections: Detection[]
  products: Product[]
}

export interface VocabItem {
  key: string
  name_ru: string
  is_class: boolean
}

export interface Profile {
  sex: 'female' | 'male'
  age: number
  weight_kg: number
  height_cm: number
  activity: 'minimal' | 'light' | 'moderate' | 'high' | 'extreme'
  goal: 'lose' | 'keep' | 'gain'
}

export interface NormResponse {
  daily_kcal: number
  meals: Record<Meal, [number, number]>
  protein_g: number
  fat_g: number
  carbs_g: number
}

export interface PantryItem {
  key: string
  name_ru: string
  group: 'staple' | 'pantry'
  n_recipes: number
}

export interface Item {
  en: string
  ru: string
}

export interface Recipe {
  id: number
  name: string
  minutes: number
  kcal: number
  protein_g: number
  fat_g: number
  carbs_g: number
  rating: number | null
  n_ratings: number
  n_ingredients: number
  n_used: number
  used: Item[]
  missing: Item[]
  substitutions: Substitution[]
}

export interface Substitution {
  missing: Item
  use: Item
}

export interface RecipeDetails extends Recipe {
  description: string
  ingredients: (Item & { key: string })[]   // key: name used in missing / substitutions
  steps: string[]
}

export interface RecipesRequest {
  products: string[]
  staples: string[] | null
  daily_kcal?: number | null
  meal?: Meal | null
  max_kcal?: number | null
  min_protein_g?: number | null
  max_minutes?: number | null
  max_missing: number
  exclude: string[]
  top_k?: number
  eaten_kcal?: number
  eaten_meals?: Meal[]
}

export interface RecipesResponse {
  recipes: Recipe[]
  n_candidates: number
  n_cook_now: number
  kcal_range: [number | null, number | null] | null
  buy_one: { item: Item; n_recipes: number }[]
}

export interface ChatResponse {
  text: string
  recipe: Recipe | null
  title_ru: string | null
  why: string | null
  steps: string[]
  substitutions: Substitution[]
  meal: Meal | null
  shopping_list: Item[]
  filters: Record<string, unknown>
  grounded: boolean | null
  seconds: number
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + path, init)
  if (!res.ok) {
    let msg = `Ошибка сервера (${res.status})`
    try {
      const body = await res.json()
      if (typeof body.detail === 'string') msg = body.detail
    } catch {
      /* not JSON */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  vocab: () => call<VocabItem[]>('/vocab'),
  pantry: () => call<PantryItem[]>('/pantry'),
  recognize: (file: File, mode: Mode) => {
    const fd = new FormData()
    fd.append('image', file)
    fd.append('mode', mode)
    return call<RecognizeResponse>('/recognize', { method: 'POST', body: fd })
  },
  norm: (p: Profile) => call<NormResponse>('/norm', json(p)),
  recipes: (r: RecipesRequest) => call<RecipesResponse>('/recipes', json(r)),
  recipe: (id: number, r: RecipesRequest) => call<RecipeDetails>(`/recipe/${id}`, json(r)),
  chat: (body: { message: string; products: string[]; staples: string[] | null; daily_kcal: number | null;
    eaten_kcal: number; eaten_meals: Meal[] }) => call<ChatResponse>('/chat', json(body)),
}

export const MEAL_RU: Record<Meal, string> = {
  breakfast: 'Завтрак',
  lunch: 'Обед',
  dinner: 'Ужин',
  snack: 'Перекус',
}
