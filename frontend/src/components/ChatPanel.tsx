import { useEffect, useRef, useState } from 'react'
import { api, type ChatResponse } from '../api'
import type { DayTotals } from '../diary'
import { CookButton } from './CookButton'
import { Fit, Macros, type CookProps } from './RecipesPanel'

interface Props extends CookProps {
  products: string[]
  staples: string[]
  dailyKcal: number | null
  day: DayTotals
}

type Msg = { role: 'user'; text: string } | { role: 'bot'; res: ChatResponse } | { role: 'error'; text: string }

const EXAMPLES = [
  'Что-то белковое на ужин, минут за 30',
  'Лёгкий завтрак до 400 ккал',
  'Суп без грибов, ничего не докупать',
]

export function ChatPanel({ products, staples, dailyKcal, day, defaultMeal, onCook }: Props) {
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef<HTMLDivElement>(null)

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [msgs, busy])

  async function send(message: string) {
    if (!message.trim() || busy) return
    setMsgs((m) => [...m, { role: 'user', text: message }])
    setText('')
    setBusy(true)
    try {
      const res = await api.chat({ message, products, staples, daily_kcal: dailyKcal, eaten_kcal: Math.round(day.kcal), eaten_meals: day.meals })
      setMsgs((m) => [...m, { role: 'bot', res }])
    } catch (e) {
      setMsgs((m) => [...m, { role: 'error', text: (e as Error).message }])
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="chat">
      <p className="muted small">
        Напишите, что хочется. Ассистент ищет рецепты в базе Food.com по вашим продуктам и выбирает один.
        Работает локальная модель Qwen3-4B; калории и состав берутся из базы, а не придумываются моделью.
      </p>
      {!products.length && <p className="empty">Сначала отметьте продукты в холодильнике.</p>}

      <div className="messages">
        {msgs.map((m, i) =>
          m.role === 'user' ? <div key={i} className="msg user">{m.text}</div>
            : m.role === 'error' ? <div key={i} className="msg error">{m.text}</div>
              : <BotAnswer key={i} res={m.res} defaultMeal={defaultMeal} onCook={onCook} />,
        )}
        {busy && <div className="msg bot typing">Подбираю рецепт… Первый запрос дольше: модель загружается в память.</div>}
        <div ref={end} />
      </div>

      {msgs.length === 0 && products.length > 0 && (
        <div className="examples">
          {EXAMPLES.map((e) => <button key={e} className="pill" onClick={() => send(e)}>{e}</button>)}
        </div>
      )}
      <form className="add" onSubmit={(e) => { e.preventDefault(); send(text) }}>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Например: быстрый ужин без свинины"
          disabled={!products.length} maxLength={1000} />
        <button type="submit" disabled={busy || !text.trim() || !products.length}>Спросить</button>
      </form>
    </div>
  )
}

function BotAnswer({ res, defaultMeal, onCook }: CookProps & { res: ChatResponse }) {
  const r = res.recipe
  if (!r) return <div className="msg bot">{res.text}</div>
  return (
    <div className="msg bot">
      <h3>{res.title_ru ?? r.name}</h3>
      <p className="muted small">{r.name} · ⏱ {r.minutes} мин{r.rating != null && <> · ★ {r.rating.toFixed(1)}</>}</p>
      <Macros r={r} />
      {res.why && <p>{res.why}</p>}
      {res.steps.length > 0 && (
        <>
          <h4>Как готовить</h4>
          <ol className="steps">{res.steps.map((s, i) => <li key={i}>{s}</li>)}</ol>
        </>
      )}
      <Fit r={{ ...r, missing: res.shopping_list, substitutions: [...r.substitutions, ...res.substitutions] }} />
      <CookButton recipe={r} titleRu={res.title_ru} defaultMeal={res.meal ?? defaultMeal} onCook={onCook} />
      {res.grounded === false && <p className="muted small">Модель ответила не по формату — показан лучший рецепт из поиска.</p>}
      <p className="muted small">Ответ за {res.seconds} с</p>
    </div>
  )
}
