import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, MEAL_RU, type Meal, type PantryItem, type Recipe, type RecognizeResponse, type VocabItem } from './api'
import { useStored, type Have } from './catalog'
import { mealNow, today, totals, type Diary, type Entry } from './diary'
import { CabinetSheet } from './components/CabinetSheet'
import { ChatPanel } from './components/ChatPanel'
import { Kitchen } from './components/Kitchen'
import { PhotoSheet } from './components/PhotoSheet'
import { ProfilePage } from './components/ProfilePage'
import { useNorm, type UserProfile } from './profile'
import { LikedList, RecipesPanel, type Liked } from './components/RecipesPanel'
import { TodayCard } from './components/TodayCard'

type Tab = 'fridge' | 'profile' | 'recipes'
type RecipesTab = 'search' | 'chat' | 'liked'

export default function App() {
  const [tab, setTab] = useState<Tab>('fridge')
  const [rtab, setRtab] = useState<RecipesTab>('search')
  const [have, setHave] = useStored<Record<string, Have>>('ftf-have', {})
  const [staples, setStaples] = useStored<string[] | null>('ftf-staples', null)
  const [profile, setProfile] = useStored<UserProfile | null>('ftf-profile', null)
  const [liked, setLiked] = useStored<Liked>('ftf-liked', {})
  const [vocab, setVocab] = useState<VocabItem[]>([])
  const [pantry, setPantry] = useState<PantryItem[]>([])
  const [sheet, setSheet] = useState<'photo' | 'cabinet' | null>(null)
  const [offline, setOffline] = useState(false)
  const [text, setText] = useState('')
  const [diary, setDiary] = useStored<Diary>('ftf-diary', {})
  const [meal, setMeal] = useState<Meal | ''>(() => mealNow())
  const [toast, setToast] = useState<string | null>(null)
  const norm = useNorm(profile)
  const day = totals(diary[today()] ?? [])

  useEffect(() => {
    api.vocab().then(setVocab).catch(() => setOffline(true))
    api.pantry().then((p) => {
      setPantry(p)
      setStaples((s) => s ?? p.filter((x) => x.group === 'staple').map((x) => x.key)) // first visit: basics are at home
    }).catch(() => setOffline(true))
  }, [setStaples])

  const names = useMemo(() => Object.fromEntries(vocab.filter((v) => v.is_class).map((v) => [v.key, v.name_ru])), [vocab])
  const products = Object.keys(have)

  function toggle(key: string) {
    setHave((h) => {
      const next = { ...h }
      if (next[key]) delete next[key]
      else next[key] = { key, name_ru: names[key] ?? key, source: 'tap' }
      return next
    })
  }

  const addProduct = useCallback((key: string, name_ru: string) => {
    setHave((h) => (h[key] ? h : { ...h, [key]: { key, name_ru, source: 'manual' } }))
  }, [setHave])

  function addTyped() {
    const s = text.trim().toLowerCase()
    if (!s) return
    const v = vocab.find((x) => x.name_ru.toLowerCase() === s)
    addProduct(v ? v.key : s, v ? v.name_ru : text.trim())
    setText('')
  }

  // a new photo replaces what the previous photo found; products tapped or typed by hand stay
  function applyPhoto(r: RecognizeResponse, keys: string[]) {
    setHave((h) => {
      const next = Object.fromEntries(Object.entries(h).filter(([, v]) => v.source !== 'photo'))
      for (const p of r.products) {
        if (keys.includes(p.key)) next[p.key] = { key: p.key, name_ru: p.name_ru, source: 'photo', confidence: p.confidence ?? undefined }
      }
      return next
    })
    setSheet(null)
  }

  const like = useCallback((r: Recipe) => {
    setLiked((l) => {
      const next = { ...l }
      if (next[r.id]) delete next[r.id]
      else next[r.id] = { ...r, liked_at: Date.now() }
      return next
    })
  }, [setLiked])

  function cook(e: Entry) {
    const d = today()
    setDiary((x) => ({ ...x, [d]: [...(x[d] ?? []), e] }))
    const left = norm ? Math.round(norm.daily_kcal - day.kcal - e.kcal) : null
    setToast(`${MEAL_RU[e.meal]}: +${Math.round(e.kcal)} ккал${left !== null ? ` · осталось ${Math.max(0, left)}` : ''}`)
    setTimeout(() => setToast(null), 3500)
  }

  function removeEntry(id: string) {
    const d = today()
    setDiary((x) => ({ ...x, [d]: (x[d] ?? []).filter((e) => e.id !== id) }))
  }

  function pickMeal(m: Meal) {
    setMeal(m)
    setTab('recipes')
    setRtab('search')
  }

  const st = staples ?? []
  const cookProps = { defaultMeal: meal || mealNow(), onCook: cook }
  const nLiked = Object.keys(liked).length

  return (
    <div className="app">
      {offline && <p className="banner">Сервер недоступен. Запустите бэкенд: <code>uvicorn app.main:app</code> в папке backend.</p>}

      {tab === 'fridge' && (
        <div className="page">
          <header className="top">
            <div>
              <p className="eyebrow">Fridge to Fork</p>
              <h1>{profile?.name ? `${profile.name}, что у вас есть?` : 'Что у вас есть?'}</h1>
            </div>
          </header>
          <p className="muted">Откройте холодильник и отметьте продукты — или сфотографируйте свой.</p>

          <Kitchen names={names} have={have} onToggle={toggle} onCamera={() => setSheet('photo')}
            onCabinet={() => setSheet('cabinet')} cabinetCount={st.length} />

          <form className="add" onSubmit={(e) => { e.preventDefault(); addTyped() }}>
            <input list="vocab" value={text} onChange={(e) => setText(e.target.value)} placeholder="Нет на полках? Например, сметана" />
            <datalist id="vocab">{vocab.map((v) => <option key={v.name_ru} value={v.name_ru} />)}</datalist>
            <button type="submit" disabled={!text.trim()}>Добавить</button>
          </form>

          <div className="cta">
            <div>
              <b>{products.length}</b> в холодильнике · <b>{st.length}</b> в шкафчике
              {products.length > 0 && <button className="link" onClick={() => setHave({})}>очистить</button>}
            </div>
            <button className="primary" disabled={!products.length} onClick={() => { setTab('recipes'); setRtab('search') }}>
              Подобрать рецепты →
            </button>
          </div>
        </div>
      )}

      {tab === 'profile' && (
        <ProfilePage profile={profile} onSave={setProfile} norm={norm}>
          <TodayCard norm={norm} day={day} products={products} staples={st} exclude={profile?.exclude ?? []}
            onRemove={removeEntry} onPickMeal={pickMeal} />
        </ProfilePage>
      )}

      {tab === 'recipes' && (
        <div className="page">
          <header className="top"><h1>Рецепты</h1></header>
          <div className="segmented">
            <button className={rtab === 'search' ? 'on' : ''} onClick={() => setRtab('search')}>Подбор</button>
            <button className={rtab === 'chat' ? 'on' : ''} onClick={() => setRtab('chat')}>Ассистент</button>
            <button className={rtab === 'liked' ? 'on' : ''} onClick={() => setRtab('liked')}>♥ {nLiked || ''}</button>
          </div>
          <div hidden={rtab !== 'search'}>
            <RecipesPanel products={products} staples={st} exclude={profile?.exclude ?? []} norm={norm} day={day}
              meal={meal} onMeal={setMeal} liked={liked} onLike={like} onAddProduct={addProduct} {...cookProps} />
          </div>
          <div hidden={rtab !== 'chat'}>
            <ChatPanel products={products} staples={st} dailyKcal={norm?.daily_kcal ?? null} day={day} {...cookProps} />
          </div>
          {rtab === 'liked' && <LikedList liked={liked} onLike={like} products={products} staples={st} {...cookProps} />}
        </div>
      )}

      <nav className="tabbar">
        <button className={tab === 'fridge' ? 'on' : ''} onClick={() => setTab('fridge')}>
          <svg viewBox="0 0 24 24"><rect x="5" y="2.5" width="14" height="19" rx="3" /><path d="M5 10h14M8.5 6v1.5M8.5 13v3" /></svg>
          Холодильник
        </button>
        <button className={tab === 'profile' ? 'on' : ''} onClick={() => setTab('profile')}>
          <svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="4" /><path d="M4 21c1.5-4 4.5-6 8-6s6.5 2 8 6" /></svg>
          Профиль
        </button>
        <button className={tab === 'recipes' ? 'on' : ''} onClick={() => setTab('recipes')}>
          <svg viewBox="0 0 24 24"><path d="M5 4h11a3 3 0 0 1 3 3v13H8a3 3 0 0 1-3-3z" /><path d="M5 17a3 3 0 0 1 3-3h11M9 8h6" /></svg>
          Рецепты
        </button>
      </nav>

      {toast && <div className="toast" role="status">{toast}</div>}
      {sheet === 'photo' && <PhotoSheet onClose={() => setSheet(null)} onApply={applyPhoto} />}
      {sheet === 'cabinet' && <CabinetSheet items={pantry} staples={st} onChange={setStaples} onClose={() => setSheet(null)} />}
    </div>
  )
}
