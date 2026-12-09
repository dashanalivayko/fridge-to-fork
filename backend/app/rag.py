"""RAG over Food.com: retrieval = hard filters (recipe_search) + semantic ranking (bge-m3 embeddings),
generation = a local LLM (Qwen3-4B-Instruct) that parses the request and writes the answer.

The LLM never produces numbers: it returns filters and the id of a recipe from the candidates;
names, calories and macros in the final answer come from the data.
"""

import re
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

from .ingredients_ru import RU
from .labels_ru import ru_name
from .recipe_search import MEAL_EXCLUDE_TAGS, MEAL_PREFER_TAGS, RecipeIndex, contains, meal_window, words

EMB_MODEL = "BAAI/bge-m3"
LLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


# --- retrieval: semantic part ------------------------------------------------------------------

def recipe_text(name: str, description: str, ingredients: list[str]) -> str:
    """Text that represents a recipe for the embedding model. Tags are left out on purpose:
    the notebook uses them as relevance labels."""
    desc = " ".join(str(description).split())[:300]
    return f"{' '.join(name.split())}. {desc} Ingredients: {', '.join(ingredients)}."


class SemanticIndex:
    def __init__(self, emb: np.ndarray, encoder):
        self.emb = emb.astype(np.float32)          # normalised, recipes x dim
        self.encoder = encoder

    @staticmethod
    def load_encoder(device: str = "cuda", max_seq_length: int = 256):
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(EMB_MODEL, device=device)
        enc.max_seq_length = max_seq_length
        if device == "cuda":
            enc.half()
        return enc

    @staticmethod
    def build(texts: list[str], encoder, batch_size: int = 128) -> np.ndarray:
        return encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=True).astype(np.float16)

    def scores(self, query: str) -> np.ndarray:
        q = self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        return self.emb @ q


# --- generation: local LLM with JSON answers ---------------------------------------------------

class LocalLLM:
    def __init__(self, model_id: str = LLM_MODEL, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device,
                                                          use_kernels=False)  # no hub kernel downloads
        self.model.eval()

    def chat(self, messages: list[dict], max_new_tokens: int = 512) -> str:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def json_call(self, system: str, user: str, schema: type[BaseModel], max_new_tokens: int = 512,
                  retries: int = 1):
        """Ask for JSON, validate it with pydantic, retry once with the error message.
        Returns (parsed or None, raw text, attempts)."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        raw = ""
        for attempt in range(1, retries + 2):
            raw = self.chat(messages, max_new_tokens)
            m = re.search(r"\{.*\}", raw, re.S)
            try:
                if not m:
                    raise ValueError("no JSON object in the answer")
                return schema.model_validate_json(m.group(0)), raw, attempt
            except (ValidationError, ValueError) as e:
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"Invalid JSON: {str(e)[:300]}. Reply with the JSON object only."}]
        return None, raw, retries + 1


# --- step 1: request -> filters ----------------------------------------------------------------

class QueryFilters(BaseModel):
    meal: Literal["breakfast", "lunch", "dinner", "snack"] | None = None
    max_kcal: float | None = None
    min_protein_g: float | None = None
    max_minutes: int | None = None
    exclude: list[str] = []
    wish: str = ""
    max_missing: int = 2


PARSE_SYSTEM = """You turn a cooking request written in Russian into search filters for an English recipe database.
Reply with one JSON object and nothing else:
{"meal": "breakfast"|"lunch"|"dinner"|"snack"|null, "max_kcal": number|null, "min_protein_g": number|null,
 "max_minutes": integer|null, "exclude": [English ingredient words], "wish": "English text", "max_missing": integer}

Rules:
- meal: only if the request names a meal (завтрак, обед, ужин, перекус); otherwise null.
- max_kcal: calories per portion, only if a number is given. min_protein_g: grams, only if a number is given.
- max_minutes: total cooking time if mentioned ("за полчаса" = 30, "быстро" without a number = null).
- exclude: ingredients the user does not eat or is allergic to, in English, singular ("грибы" -> "mushroom",
  "свинина" -> "pork", "молочка"/"лактоза" -> "milk", "cheese", "cream", "butter", "yogurt").
- wish: what kind of dish or taste the user wants, a short English phrase for semantic search
  ("суп" -> "soup", "что-то сладкое" -> "sweet dessert", "белковое" -> "high protein"); "" if nothing.
  Do not repeat meal, calories, time or exclusions in wish.
- max_missing: how many products the user agrees to buy: "ничего не докупать" -> 0, "один продукт" -> 1; default 2.

Example: "хочу что-то белковое на ужин без грибов, минут за 30, до 600 ккал" ->
{"meal": "dinner", "max_kcal": 600, "min_protein_g": null, "max_minutes": 30, "exclude": ["mushroom"], "wish": "high protein", "max_missing": 2}
Example: "привет" ->
{"meal": null, "max_kcal": null, "min_protein_g": null, "max_minutes": null, "exclude": [], "wish": "", "max_missing": 2}"""


def parse_request(llm: LocalLLM, text: str):
    return llm.json_call(PARSE_SYSTEM, text, QueryFilters, max_new_tokens=200)


# --- step 2: candidates -> answer --------------------------------------------------------------

class Substitution(BaseModel):
    missing: str
    use: str


class LLMAnswer(BaseModel):
    recipe_id: int
    title_ru: str
    why: str
    steps: list[str]
    substitutions: list[Substitution] = []


ANSWER_SYSTEM = """Ты помогаешь выбрать рецепт из продуктов в холодильнике. Тебе дают запрос пользователя, его продукты
и несколько рецептов-кандидатов из базы (на английском). Выбери ОДИН рецепт, который лучше всего подходит под запрос.
Отвечай только JSON-объектом:
{"recipe_id": id выбранного рецепта из списка, "title_ru": "название по-русски",
 "why": "1–2 предложения по-русски, почему этот рецепт подходит",
 "steps": ["шаги приготовления по-русски, кратко, строго по шагам рецепта"],
 "substitutions": [{"missing": "недостающий ингредиент", "use": "чем заменить из продуктов пользователя или базовых, либо \\"купить\\""}]}
Правила: recipe_id — только из списка кандидатов. Не придумывай ингредиенты, граммовки и калории.
В "why" и "steps" упоминай только продукты из ingredients выбранного рецепта (или его готовых замен).
Поле "replace" у кандидата — проверенные замены из базы: используй их в шагах, не повторяй в substitutions.
substitutions — только для ингредиентов из поля missing выбранного рецепта, если можешь предложить разумную замену."""


def format_candidates(text: str, products: list[str], cands: pd.DataFrame, steps_of: dict[int, list[str]]) -> str:
    lines = [f"Запрос: {text or '(без пожеланий)'}", f"Продукты пользователя: {', '.join(products)}", "Кандидаты:"]
    for r in cands.itertuples():
        steps = " | ".join(s[:150] for s in steps_of[r.id][:10])
        lines.append(f"- id {r.id}: {r.name}; {r.minutes} мин; {r.kcal:.0f} ккал; белок {r.protein_g:.0f} г; "
                     f"ingredients: {', '.join(r.ingredients)}; missing: {', '.join(r.missing) or 'нет'}; "
                     f"replace: {', '.join(f'{m} -> {u}' for m, u in r.substitutions) or 'нет'}; steps: {steps}")
    return "\n".join(lines)


class Pair(BaseModel):
    en: str
    ru: str


class Translation(BaseModel):
    items: list[Pair]


TRANSLATE_SYSTEM = """Ты переводишь названия ингредиентов из английской базы рецептов на русский, как их пишут в списке покупок.
Для каждой строки запроса верни пару {"en": исходная строка без изменений, "ru": перевод}.
Отвечай только JSON: {"items": [{"en": "...", "ru": "..."}]}"""

_ru_cache: dict[str, str] = dict(RU)


def _looks_russian(s: str) -> bool:
    """Cyrillic text without stray Latin letters inside words (e.g. 'нoodles')."""
    return bool(re.search(r"[а-яё]", s, re.I)) and not re.search(r"[а-яё][a-z]|[a-z][а-яё]", s, re.I)


def translate_items(llm: LocalLLM | None, items: list[str]) -> list[str]:
    """Russian names for Food.com ingredient strings: hand-written dictionary (top 300), then the LLM for the rest.
    A translation the LLM gets wrong in form is dropped and the English name stays."""
    todo = [i for i in dict.fromkeys(items) if i not in _ru_cache]
    if todo and llm is not None:
        tr, _, _ = llm.json_call(TRANSLATE_SYSTEM, "\n".join(todo), Translation, max_new_tokens=40 * len(todo) + 50)
        for pair in (tr.items if tr else []):
            if pair.en in todo and _looks_russian(pair.ru):
                _ru_cache[pair.en] = pair.ru.strip()
    return [_ru_cache.get(i, i) for i in items]


def answer(text: str, products: list[str], index: RecipeIndex, sem: SemanticIndex, llm: LocalLLM,
           daily_kcal: float | None = None, staples: list[str] | None = None, top_n: int = 5,
           eaten_kcal: float = 0.0, eaten_meals=()) -> dict:
    t0 = time.time()
    f, raw_f, _ = parse_request(llm, text)
    f = f or QueryFilters()
    t_parse = time.time() - t0

    kcal_lo, kcal_hi = (meal_window(daily_kcal, f.meal, eaten_kcal, eaten_meals) if f.meal and daily_kcal
                        else (None, None))
    if f.max_kcal:   # the user's own limit wins over the meal window
        kcal_hi = min(kcal_hi, f.max_kcal) if kcal_hi else f.max_kcal
        if kcal_lo and kcal_lo > kcal_hi:
            kcal_lo = None
    kcal_range = (kcal_lo, kcal_hi) if (kcal_lo or kcal_hi) else None
    rank = sem.scores(f.wish) if f.wish else None
    res = index.search(products, staples=staples, max_missing=f.max_missing, kcal_range=kcal_range,
                       min_protein_g=f.min_protein_g, max_minutes=f.max_minutes, exclude_ingredients=f.exclude,
                       exclude_tags=MEAL_EXCLUDE_TAGS[f.meal] if f.meal else None, top_k=top_n, rank_by=rank,
                       prefer_tags=MEAL_PREFER_TAGS[f.meal] if f.meal else None)
    out = {"filters": f, "kcal_range": kcal_range, "candidates": res.recipes, "n_candidates": res.n_candidates,
           "t_parse": t_parse}
    if res.recipes.empty:
        out.update(choice=None, llm=None, grounded=None, shopping_list=[], substitutions=[], t_total=time.time() - t0,
                   text="Под эти условия рецептов не нашлось — попробуйте разрешить докупить больше продуктов "
                        "или убрать ограничение по калориям/времени.")
        return out

    steps_of = dict(zip(res.recipes["id"], index.df.loc[res.recipes["row"], "steps"]))
    ans, raw_a, attempts = llm.json_call(ANSWER_SYSTEM, format_candidates(text, products, res.recipes, steps_of),
                                         LLMAnswer, max_new_tokens=900)
    ids = set(res.recipes["id"])
    grounded = ans is not None and ans.recipe_id in ids
    choice = res.recipes[res.recipes["id"] == (ans.recipe_id if grounded else res.recipes["id"].iloc[0])].iloc[0]
    subs = [s for s in (ans.substitutions if grounded else [])
            if any(contains(words(m), words(s.missing)) or contains(words(s.missing), words(m)) for m in choice["missing"])]
    replaced = {s.missing for s in subs if "купить" not in s.use.lower()}
    shopping = [m for m in choice["missing"] if not any(contains(words(m), words(r)) or contains(words(r), words(m))
                                                        for r in replaced)]
    shopping_ru = translate_items(llm, shopping) if shopping else []
    out.update(choice=choice, llm=ans if grounded else None, grounded=grounded, raw_answer=raw_a,
               dropped_substitutions=len(ans.substitutions) - len(subs) if grounded else 0,
               shopping_list=shopping, shopping_list_ru=shopping_ru, substitutions=subs, t_total=time.time() - t0)
    out["text"] = render(choice, ans if grounded else None,
                         [Substitution(missing=ru_name(m), use=ru_name(u)) for m, u in choice["substitutions"]] + subs, shopping, shopping_ru)
    return out


def render(choice, ans: LLMAnswer | None, subs: list[Substitution], shopping: list[str],
           shopping_ru: list[str] | None = None) -> str:
    title = ans.title_ru if ans else choice["name"]
    lines = [f"**{title}** ({choice['name']})",
             f"{choice['kcal']:.0f} ккал · белки {choice['protein_g']:.0f} г · жиры {choice['fat_g']:.0f} г · "
             f"углеводы {choice['carbs_g']:.0f} г на порцию · {choice['minutes']} мин"]
    if ans:
        lines += ["", ans.why, "", "Как готовить:"] + [f"{i}. {s}" for i, s in enumerate(ans.steps, 1)]
    if subs:
        lines += ["", "Замены:"] + [f"- {s.missing} → {s.use}" for s in subs]
    names = [ru if ru == en else f"{ru} ({en})" for ru, en in zip(shopping_ru or shopping, shopping)]
    lines += ["", "Докупить: " + (", ".join(names) if names else "ничего")]
    return "\n".join(lines)
