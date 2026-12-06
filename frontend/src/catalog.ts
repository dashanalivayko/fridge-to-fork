import { useEffect, useState } from 'react'

// How the 55 detector classes are laid out in the fridge. Names come from the backend (/vocab).
export interface Shelf {
  title: string
  keys: string[]
}

export const SHELVES: Shelf[] = [
  { title: 'Молочное и яйца', keys: ['milk', 'yoghurt', 'cheese', 'butter', 'cream', 'egg'] },
  { title: 'Мясо и рыба', keys: ['chicken', 'beef', 'pork', 'mutton', 'ham', 'bacon', 'fish', 'prawn', 'anchovy', 'bean_curd'] },
  { title: 'Фрукты и ягоды', keys: ['apple', 'banana', 'orange', 'lemon', 'lime', 'mango', 'avocado', 'strawberry', 'blueberry'] },
  {
    title: 'Овощи',
    keys: ['tomato', 'cucumber', 'bell_pepper', 'carrot', 'onion', 'garlic', 'potato', 'cabbage', 'broccoli',
      'cauliflower', 'zucchini', 'eggplant', 'pumpkin', 'radish', 'celery', 'mushroom', 'beans', 'okra'],
  },
  { title: 'Зелень и пряное', keys: ['lettuce', 'green_onion', 'cilantro', 'chili_pepper', 'ginger', 'bok_choy', 'pandan_leaves'] },
  { title: 'Хлеб, крупы и прочее', keys: ['bread', 'rice', 'noodles', 'tomato_paste', 'peanut'] },
]

export const EMOJI: Record<string, string> = {
  milk: '🥛', cheese: '🧀', butter: '🧈', egg: '🥚', chicken: '🍗', beef: '🥩', pork: '🍖', mutton: '🍖',
  ham: '🍖', bacon: '🥓', fish: '🐟', prawn: '🦐', anchovy: '🐟', apple: '🍎', banana: '🍌', orange: '🍊',
  lemon: '🍋', mango: '🥭', avocado: '🥑', strawberry: '🍓', blueberry: '🫐', tomato: '🍅', cucumber: '🥒',
  bell_pepper: '🫑', carrot: '🥕', onion: '🧅', garlic: '🧄', potato: '🥔', cabbage: '🥬', broccoli: '🥦',
  zucchini: '🥒', eggplant: '🍆', pumpkin: '🎃', mushroom: '🍄', beans: '🫛', lettuce: '🥬', cilantro: '🌿',
  chili_pepper: '🌶️', ginger: '🫚', bok_choy: '🥬', pandan_leaves: '🌿', green_onion: '🌱', bread: '🍞',
  rice: '🍚', noodles: '🍜', tomato_paste: '🥫', peanut: '🥜', yoghurt: '🥣',
}

/** State that survives a page reload. */
export function useStored<T>(key: string, initial: T) {
  const [v, setV] = useState<T>(() => {
    const s = localStorage.getItem(key)
    return s ? (JSON.parse(s) as T) : initial
  })
  useEffect(() => {
    localStorage.setItem(key, JSON.stringify(v))
  }, [key, v])
  return [v, setV] as const
}

/** A product the user has: a detector class or anything typed by hand. */
export interface Have {
  key: string
  name_ru: string
  source: 'photo' | 'tap' | 'manual'
  confidence?: number
}
