"""Generator for 10_substitutions.ipynb (run from the repo root: python notebooks/_make10.py)."""
import json
import uuid

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# 10 · Замены ингредиентов: граф из Recipe1MSubs

Сейчас всё, чего нет у пользователя, уходит в «докупить». Но часто продукт можно заменить: нет сметаны — подойдёт йогурт.
Замены, которые придумывает LLM, ненадёжны (см. 09), поэтому берём **реальные замены людей**.

**Recipe1MSubs** (Fatemi et al., 2023, [arXiv:2302.07960](https://arxiv.org/abs/2302.07960), CC BY-NC 4.0): ~70 тыс. пар
«ингредиент → замена», извлечённых из комментариев к рецептам Recipe1M («I used yogurt instead of sour cream»).
Скачивается без самого Recipe1M: файлы `*_comments_subs.pkl` и словарь синонимов `vocab_ingrs.pkl` из репозитория `facebookresearch/gismo`.

План:
1. Смотрим данные.
2. Сравниваем три простых способа предлагать замену на отложенном тесте (hit@k):
   частоты из train, близость эмбеддингов bge-m3, и их комбинация.
3. Лучший способ переносим на ингредиенты Food.com и строим граф замен `data/processed/substitutes.json`.
4. Встраиваем в поиск: ингредиент, который можно заменить тем, что есть дома, не считается покупкой.
   Два ограничения: не больше двух замен на рецепт и не заменяем то, что есть в названии
   («свиные отбивные» с курицей — уже другое блюдо).
   Проверяем, сколько рецептов становится доступно.
""")

code("""
import sys
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path("../backend").resolve()))
from app.recipe_search import RecipeIndex, words
from app.labels_ru import CLASS_RU, ru_name

RAW = Path("../data/raw/recipe1msubs").resolve()
PROC = Path("../data/processed").resolve()
REPORTS = Path("../reports")
SEED = 42

def load(split):
    with open(RAW / f"{split}_comments_subs.pkl", "rb") as f:     # plain lists and dicts, checked with pickletools
        return pickle.load(f)

class SafeUnpickler(pickle.Unpickler):
    \"\"\"vocab_ingrs.pkl stores an object of the GISMo Vocabulary class; we only need its attributes.\"\"\"
    def find_class(self, module, name):
        if (module, name) == ("inv_cooking.datasets.vocabulary", "Vocabulary"):
            return type("Vocabulary", (), {})
        raise pickle.UnpicklingError(f"blocked {module}.{name}")

with open(RAW / "vocab_ingrs.pkl", "rb") as f:
    vocab = SafeUnpickler(f).load()
w2c = vocab.word2idx                    # ingredient name -> cluster of synonyms
c2w = {i: (w if isinstance(w, list) else [w]) for i, w in vocab.idx2word.items()}

splits = {s: load(s) for s in ["train", "val", "test"]}
print({s: len(v) for s, v in splits.items()}, "пар;", len(c2w), "кластеров ингредиентов")
splits["train"][0]
""")

md("## 1. Данные")

code("""
pairs = pd.DataFrame([{"split": s, "from": a, "to": b} for s, v in splits.items() for a, b in (x["subs"] for x in v)])
cnt = pairs.groupby(["from", "to"]).size().sort_values(ascending=False)
print(f"уникальных пар: {len(cnt)}, встречаются 1 раз: {(cnt == 1).mean():.0%}")
print(f"исходных ингредиентов: {pairs['from'].nunique()}, замен: {pairs['to'].nunique()}")
cnt.head(20).rename("раз").reset_index()
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
per_from = pairs.groupby("from").size().sort_values(ascending=False)
ax[0].loglog(np.arange(1, len(per_from) + 1), per_from.values)
ax[0].set(title="Сколько замен у ингредиента (ранг)", xlabel="ранг ингредиента", ylabel="пар")
ax[1].hist(np.log10(cnt.values), bins=30)
ax[1].set(title="Частота пары, log10", xlabel="log10(раз)", ylabel="пар")
plt.tight_layout()
""")

md("""
Длинный хвост: несколько сотен ингредиентов (масло, сметана, молоко, сливки) дают большую часть пар,
а 70 % пар встречаются один раз — это шум или очень личные замены. Поэтому в граф берём только повторяющиеся пары.
""")

md("""
## 2. Как предлагать замену: сравнение на отложенном тесте

Задача: по ингредиенту `a` выдать ранжированный список замен; верно, если замена из теста попала в первые k (hit@k).
Сравнение идёт на уровне кластеров синонимов GISMo (`sour_cream` и `soy_sour_cream` — один кластер), как в статье.

- **Частоты**: P(b | a) по парам train (lookup table).
- **Эмбеддинги**: косинусная близость названий в bge-m3 (та же модель, что в RAG из 09). Не требует пар вообще.
- **Комбинация**: частоты, а если у `a` в train замен меньше k — добиваем список по эмбеддингам.
""")

code("""
def cl(name):
    return w2c.get(name)

def to_clusters(data):
    out = [(cl(a), cl(b)) for a, b in (x["subs"] for x in data)]
    return [(a, b) for a, b in out if a is not None and b is not None and a != b]

train_c, val_c, test_c = (to_clusters(splits[s]) for s in ["train", "val", "test"])
freq = defaultdict(Counter)
for a, b in train_c:
    freq[a][b] += 1
targets = sorted({b for _, b in train_c})                 # candidate substitutes = everything seen as a substitute
print(f"тест: {len(test_c)} пар, у {np.mean([a in freq for a, _ in test_c]):.0%} исходный ингредиент есть в train")
""")

code("""
from sentence_transformers import SentenceTransformer

enc = SentenceTransformer("BAAI/bge-m3", device="cuda")
enc.max_seq_length = 32
enc.half()
names_of = {c: c2w[c][0].replace("_", " ") for c in c2w if c2w[c] and c2w[c][0] != "<end>"}
emb_ids = sorted(names_of)
E = enc.encode([names_of[c] for c in emb_ids], batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
row_of = {c: i for i, c in enumerate(emb_ids)}
T = np.array([row_of[t] for t in targets if t in row_of])
T_ids = np.array([t for t in targets if t in row_of])
E.shape
""")

code("""
K = 10

def rank_freq(a):
    return [b for b, _ in freq[a].most_common(K)] if a in freq else []

def rank_emb(a, skip=()):
    if a not in row_of:
        return []
    sim = E[T] @ E[row_of[a]]
    out = []
    for j in np.argsort(-sim):
        b = int(T_ids[j])
        if b != a and b not in skip:
            out.append(b)
        if len(out) == K:
            break
    return out

def rank_combo(a):
    f = rank_freq(a)
    return (f + rank_emb(a, skip=set(f)))[:K]

def evaluate(pairs_c, ranker):
    ranks = []
    for a, b in pairs_c:
        r = ranker(a)
        ranks.append(r.index(b) + 1 if b in r else np.inf)
    ranks = np.array(ranks)
    return {f"hit@{k}": (ranks <= k).mean() for k in (1, 3, 10)} | {"MRR@10": np.mean(np.where(np.isfinite(ranks), 1 / ranks, 0))}

rows = []
for name, fn in [("частоты (train)", rank_freq), ("эмбеддинги bge-m3", rank_emb), ("частоты + эмбеддинги", rank_combo)]:
    for split, data in [("val", val_c), ("test", test_c)]:
        rows.append({"способ": name, "выборка": split, **evaluate(data, fn)})
subs_eval = pd.DataFrame(rows).round(3)
subs_eval.to_csv(REPORTS / "subs_eval.csv", index=False)
subs_eval
""")

code("""
seen = [(a, b) for a, b in test_c if a in freq]
unseen = [(a, b) for a, b in test_c if a not in freq]
pd.DataFrame([{"часть теста": part, "пар": len(d), **{f"{n}: hit@3": evaluate(d, fn)["hit@3"] for n, fn in
               [("частоты", rank_freq), ("эмбеддинги", rank_emb)]}} for part, d in [("ингредиент был в train", seen),
                                                                                    ("новый ингредиент", unseen)]]).round(3)
""")

code("""
examples = ["sour_cream", "heavy_cream", "butter", "buttermilk", "lemon_juice", "bacon", "mayonnaise", "egg"]
pd.DataFrame({"ингредиент": examples,
              "частоты": [", ".join(names_of[b] for b in rank_freq(cl(a))[:4]) for a in examples],
              "эмбеддинги": [", ".join(names_of[b] for b in rank_emb(cl(a))[:4]) for a in examples]})
""")

md("""
## 3. Граф замен для Food.com

Пары переносим на ингредиенты Food.com: название из Recipe1M (и все его синонимы из кластера) сопоставляем
со строкой Food.com по тем же нормализованным словам, что и в поиске (`words()` из 07). Строка Food.com дальше
либо класс детектора (`class:cheese`), либо обычный ингредиент (`v:sour cream`).

Для приложения граф строим по **всем** парам (train + val + test) — оценка выше уже сделана.
Оставляем пары, которые встретились хотя бы `MIN_COUNT` раз и составляют не меньше `MIN_SHARE` замен ингредиента,
не больше `TOP_N` замен на ингредиент. Убираем «замены», которые не продукт (вода, лёд, «жир»), и специи
вместо обычного продукта: в разметке Recipe1MSubs «pepper jack» (сыр) местами превратился в «pepper», и получалось
«сыр → молотый перец». Специей можно заменить только специю; масло, сахар, мука и уксус как замены остаются.
""")

code("""
MIN_COUNT, MIN_SHARE, TOP_N = 3, 0.05, 5
DROP = {"water", "ice", "fat", "nothing", "ice cube", "boiling water", "cold water", "hot water", "warm water"}

imap = pd.read_csv(PROC / "ingredient_map.csv")
recipes = pd.read_pickle(PROC / "recipes.pkl")
ingr_freq = Counter(i for lst in recipes["ingredients"] for i in lst)
by_words = {}
for s in sorted(imap["ingredient"], key=lambda s: -ingr_freq[s]):     # most frequent spelling wins
    by_words.setdefault(words(s), s)
staple_kw = json.loads((PROC / "staples.json").read_text())["staples"]
OK_STAPLES = {"oil", "sugar", "flour", "vinegar"}
def is_spice(s):
    # a Food.com string that is a staple other than oil / sugar / flour / vinegar (salt, spices, baking powder...)
    hits = [k for k in staple_kw if any(words(s)[i:i + len(words(k))] == words(k) for i in range(len(words(s))))]
    return bool(hits) and not set(hits) & OK_STAPLES

unit_of_str = {r.ingredient: (f"class:{r['class']}" if r.kind == "class" else f"v:{r.ingredient}")
               for _, r in imap.iterrows()}

def units(name):
    \"\"\"Food.com units for a Recipe1M ingredient name: its own spelling first, then its synonyms.\"\"\"
    names = [name] + [n for n in c2w.get(w2c.get(name), []) if n != name]
    out = []
    for n in names:
        s = by_words.get(words(n.replace("_", " ")))
        if s and s not in DROP and unit_of_str[s] not in out:
            out.append(unit_of_str[s])
    return out[:1]          # one unit per name keeps the counts honest

all_pairs = [x["subs"] for v in splits.values() for x in v]
mapped = [(ua[0], ub[0]) for a, b in all_pairs if (ua := units(a)) and (ub := units(b)) and ua[0] != ub[0]]
print(f"сопоставлено с Food.com: {len(mapped)} из {len(all_pairs)} пар ({len(mapped) / len(all_pairs):.0%})")

g = defaultdict(Counter)
for a, b in mapped:
    g[a][b] += 1
substitutes = {}
for a, c in g.items():
    total = sum(c.values())
    keep = [[b, round(n / total, 3), n] for b, n in c.most_common() if n >= MIN_COUNT and n / total >= MIN_SHARE][:TOP_N]
    a_spice = a.startswith("v:") and is_spice(a[2:])
    keep = [k for k in keep if a_spice or not (k[0].startswith("v:") and is_spice(k[0][2:]))]
    if keep:
        substitutes[a] = keep
(PROC / "substitutes.json").write_text(json.dumps(substitutes, ensure_ascii=False, indent=0))
n_edges = sum(map(len, substitutes.values()))
print(f"граф: {len(substitutes)} ингредиентов, {n_edges} замен; из них классов детектора: "
      f"{sum(u.startswith('class:') for u in substitutes)} из {len(CLASS_RU)}")
""")

code("""
def ru(unit):
    return ru_name(unit.split(":", 1)[1])

show = ["class:cream", "v:sour cream", "class:butter", "class:milk", "class:yoghurt", "v:buttermilk", "class:cheese",
        "class:egg", "v:mayonnaise", "v:cream cheese", "v:lemon juice", "class:chicken", "v:bacon", "v:white wine",
        "v:parmesan cheese"]
subs_examples = pd.DataFrame([{"нет": ru(u), "замены (доля среди замен, раз)":
                               "; ".join(f"{ru(b)} ({p:.0%}, {n})" for b, p, n in substitutes[u])}
                              for u in show if u in substitutes])
subs_examples.to_csv(REPORTS / "subs_examples.csv", index=False)
subs_examples
""")

md("""
## 4. Что даёт поиску

Берём случайные «холодильники»: 4–8 классов детектора, чем чаще класс в рецептах, тем вероятнее он в наборе;
шкафчик — базовые продукты (как по умолчанию в приложении). Для каждого считаем, сколько рецептов можно
приготовить **без покупок** и **с ≤ 1 покупкой** — без замен и с заменами из графа.
""")

code("""
index = RecipeIndex.from_files(PROC / "recipes.pkl", PROC / "staples.json", PROC / "substitutes.json")
print("ингредиентов с заменами в индексе:", len(index.subs))
rng = np.random.default_rng(SEED)
cls_freq = np.asarray(index.C.sum(axis=0)).ravel()
p = cls_freq / cls_freq.sum()
fridges = [list(rng.choice(index.classes, size=rng.integers(4, 9), replace=False, p=p)) for _ in range(200)]
staples = list(index.staples)

rows = []
for f in fridges:
    r = {"продуктов": len(f)}
    for subs in (False, True):
        for mm in (0, 1):
            res = index.search(f, staples=staples, max_missing=mm, top_k=1, substitutions=subs)
            r[f"{'с заменами' if subs else 'без замен'}, покупок ≤ {mm}"] = res.n_candidates
    rows.append(r)
effect = pd.DataFrame(rows)
summary = pd.DataFrame({
    "медиана рецептов": effect.drop(columns="продуктов").median(),
    "холодильников без единого рецепта": (effect.drop(columns="продуктов") == 0).mean().map("{:.0%}".format),
})
effect.to_csv(REPORTS / "subs_effect.csv", index=False)
summary
""")

code("""
gain = effect["с заменами, покупок ≤ 0"] / effect["без замен, покупок ≤ 0"].replace(0, np.nan)
print(f"рецептов «без покупок» с заменами больше в {gain.median():.2f} раза (медиана по холодильникам)")
demo = ["egg", "milk", "yoghurt", "tomato", "onion", "chicken"]
res = index.search(demo, staples=staples, max_missing=0, top_k=2000)
print(f"без покупок: {res.n_candidates} рецептов, из них с заменами: {(res.recipes['substitutions'].str.len() > 0).sum()}")
with_subs = res.recipes[res.recipes["substitutions"].str.len() > 0].head(10)
pd.DataFrame({"рецепт": with_subs["name"],
              "из ваших": [", ".join(ru_name(u) for u in x) for x in with_subs["used"]],
              "замены": ["; ".join(f"нет «{ru_name(m)}» → {ru_name(s)}" for m, s in x) or "—"
                         for x in with_subs["substitutions"]]})
""")

md("""
## Выводы

- **Данные.** 70 520 пар замен (train 49 044 / val 10 729 / test 10 747), 30 832 уникальных; 75 % пар встречаются
  один раз — длинный хвост, поэтому в граф берём только повторяющиеся пары. Лидеры: масло → оливковое масло (547),
  вода → куриный бульон (412), сметана → йогурт (212), яйцо → белок (222).
- **Сравнение способов (тест):** частоты из train — hit@1 **0.191**, hit@3 **0.340**, hit@10 **0.503**, MRR 0.285;
  эмбеддинги bge-m3 — hit@1 0.013, hit@10 0.119; комбинация — hit@10 0.513 (почти как частоты: у 97 % тестовых
  ингредиентов уже есть замены в train). Эмбеддинги ищут похожие *слова* («butter» → «butter bean», «nut butter»),
  а не взаимозаменяемые продукты — для замен нужны данные о том, что люди реально подставляют. Берём частоты.
- **Граф для Food.com:** 89 % пар сопоставились с ингредиентами Food.com; после фильтров (≥ 3 раз, ≥ 5 % замен
  ингредиента, ≤ 5 вариантов, без специй вместо продуктов) — 702 ингредиента и 1 529 замен, из них 51 класс детектора
  из 55. Примеры: сметана → йогурт (63 %), сливки → молоко (45 %), бекон → ветчина (22 %), майонез → сметана.
- **Эффект на поиск** (200 случайных холодильников, базовый шкафчик): рецептов «без покупок» медиана 557 → **1 128**
  (в 1,9 раза больше), с ≤ 1 покупкой 4 374 → 8 166. Ограничения в поиске: не больше двух замен на рецепт и не
  заменяем то, что есть в названии (в «свиных отбивных» свинину курицей не заменяем). Рецепты, где всё есть,
  по-прежнему выше рецептов с заменами.
- **Ограничения:** замены не учитывают контекст (масло → оливковое масло хорошо для жарки, но не для крема);
  нет количеств; «растительное масло» в шкафчике покрывает любое масло, включая кокосовое; лицензия Recipe1MSubs
  CC BY-NC — только некоммерческое использование (диплом подходит).
""")

for c in cells:
    c["id"] = uuid.uuid4().hex[:8]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("notebooks/10_substitutions.ipynb", "w"), ensure_ascii=False, indent=1)
