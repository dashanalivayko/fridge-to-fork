"""Fridge to Fork API.

/recognize  photo -> products (our YOLO detector)
/recipes    products + calorie norm + filters -> Food.com recipes with KBZhU and what to buy
/recipe/id  one recipe in full
/chat       free-text request -> RAG answer from the local LLM
"""

import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .detector import Detector
from .labels_ru import CLASS_RU, PANTRY_RU, build_lookup, ru_name
from .recipe_search import (MEAL_EXCLUDE_TAGS, MEAL_PREFER_TAGS, MEAL_SHARE, RecipeIndex, daily_calories, meal_calories,
                            meal_window)
from .schemas import (ChatRequest, ChatResponse, Detection, Ingredient, MissingItem, NormResponse, Product, PantryItem, Profile,
                      Recipe, RecipeDetails, RecipesRequest, RecipesResponse, RecognizeResponse, Substitution, Suggestion,
                      VocabItem)

state: dict = {}
_rag_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    state["index"] = RecipeIndex.from_files(config.RECIPES_PKL, config.STAPLES_JSON, config.SUBSTITUTES)
    state["row_of"] = {int(i): r for r, i in enumerate(state["index"].df["id"])}
    state["detector"] = {"table": Detector(config.DETECTOR_PATH, config.DEVICE, config.IMGSZ)}
    state["detector"]["fridge"] = (state["detector"]["table"] if config.DETECTOR_PATH_FRIDGE == config.DETECTOR_PATH
                                   else Detector(config.DETECTOR_PATH_FRIDGE, config.DEVICE, config.IMGSZ))
    state["lookup"] = build_lookup()
    index = state["index"]

    def n_recipes(k):                                          # recipes with any ingredient matching k
        cols = np.flatnonzero(index.keyword_hits[k])
        return int((np.asarray(index.A[:, cols].sum(axis=1)).ravel() > 0).sum()) if len(cols) else 0

    state["pantry"] = sorted([PantryItem(key=k, name_ru=PANTRY_RU.get(k, k), n_recipes=n_recipes(k),
                                         group="staple" if k in index.staples else "pantry")
                              for k in index.staples + index.pantry], key=lambda p: -p.n_recipes)
    print(f"ready in {time.time() - t0:.0f} s: {len(state['index'].df)} recipes, detectors fridge {config.DETECTOR_PATH_FRIDGE}, table {config.DETECTOR_PATH}")
    yield
    state.clear()


app = FastAPI(title="Fridge to Fork API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


# --- helpers -------------------------------------------------------------------------------------

def to_key(item: str) -> str:
    """Product typed in Russian -> class key / English ingredient; anything unknown is passed as is."""
    s = " ".join(item.strip().lower().split())
    return state["lookup"].get(s, s)


def item(en: str) -> MissingItem:
    return MissingItem(en=en, ru=ru_name(en))


def kcal_window(daily_kcal, meal, max_kcal, eaten_kcal=0.0, eaten_meals=()):
    lo, hi = meal_window(daily_kcal, meal, eaten_kcal, eaten_meals) if (meal and daily_kcal) else (None, None)
    if max_kcal:                                   # the user's own limit wins over the meal window
        hi = min(hi, max_kcal) if hi else max_kcal
        if lo and lo > hi:
            lo = None
    return (lo, hi) if (lo or hi) else None


def to_recipe(r, used: list[str], missing: list[str], subs: list[tuple[str, str]]) -> Recipe:
    return Recipe(id=int(r["id"]), name=r["name"], minutes=int(r["minutes"]), kcal=float(r["kcal"]),
                  protein_g=float(r["protein_g"]), fat_g=float(r["fat_g"]), carbs_g=float(r["carbs_g"]),
                  rating=None if np.isnan(r["rating"]) else float(r["rating"]), n_ratings=int(r["n_ratings"]),
                  n_ingredients=int(r["n_ingredients"]), n_used=len(used), used=[item(u) for u in used],
                  missing=[item(m) for m in missing],
                  substitutions=[Substitution(missing=item(m), use=item(u)) for m, u in subs])


def row_recipe(r) -> Recipe:
    """A row of RecipeIndex.search() results."""
    return to_recipe(r, r["used"], r["missing"], r["substitutions"])


def staples_arg(staples: list[str] | None):
    return None if staples is None else [s for s in staples if s in state["index"].keyword_hits]


# --- endpoints -----------------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_loaded": "llm" in state, "llm_enabled": config.LLM_ENABLED,
            "detector": str(config.DETECTOR_PATH), "detector_fridge": str(config.DETECTOR_PATH_FRIDGE)}


@app.get("/vocab", response_model=list[VocabItem])
def vocab():
    """Names for the product autocomplete: detector classes first, then frequent Food.com ingredients."""
    seen, out = set(), []
    for key, ru in sorted(CLASS_RU.items(), key=lambda kv: kv[1]):
        out.append(VocabItem(key=key, name_ru=ru, is_class=True))
        seen.add(ru)
    for ru, key in sorted(state["lookup"].items()):
        if ru not in seen and key not in CLASS_RU:
            out.append(VocabItem(key=key, name_ru=ru, is_class=False))
            seen.add(ru)
    return out


@app.get("/pantry", response_model=list[PantryItem])
def pantry():
    """What is kept in the kitchen cabinet, most used in recipes first."""
    return state["pantry"]


@app.post("/recognize", response_model=RecognizeResponse)
async def recognize(image: UploadFile = File(...), mode: str = Form("fridge")):
    if mode not in ("fridge", "table"):
        raise HTTPException(422, "mode must be fridge or table")
    try:
        im = Detector.load_image(await image.read())
    except Exception:
        raise HTTPException(400, "Не удалось открыть фото. Подойдут JPG, PNG или HEIC.")
    conf = config.CONF_FRIDGE if mode == "fridge" else config.CONF_TABLE
    det = state["detector"][mode].detect(im, conf, tile_conf=None if mode == "fridge" else config.TILE_CONF_TABLE)
    return RecognizeResponse(
        width=im.width, height=im.height, mode=mode, threshold=conf,
        detections=[Detection(label_ru=ru_name(d["label"]), **d) for d in det],
        products=[Product(name_ru=ru_name(p["key"]), **p) for p in Detector.products(det)])


@app.post("/norm", response_model=NormResponse)
def norm(p: Profile):
    daily = daily_calories(p.sex, p.age, p.weight_kg, p.height_cm, p.activity, p.goal)
    return NormResponse(daily_kcal=round(daily), meals={m: tuple(round(x) for x in meal_calories(daily, m))
                                                         for m in MEAL_SHARE},
                        protein_g=round(daily * 0.25 / 4), fat_g=round(daily * 0.30 / 9), carbs_g=round(daily * 0.45 / 4))


@app.post("/recipes", response_model=RecipesResponse)
def recipes(req: RecipesRequest):
    index: RecipeIndex = state["index"]
    products = [to_key(p) for p in req.products if p.strip()]
    if not products:
        raise HTTPException(422, "Добавьте хотя бы один продукт")
    filters = dict(kcal_range=kcal_window(req.daily_kcal, req.meal, req.max_kcal, req.eaten_kcal, req.eaten_meals),
                   min_protein_g=req.min_protein_g,
                   max_minutes=req.max_minutes, exclude_tags=MEAL_EXCLUDE_TAGS[req.meal] if req.meal else None,
                   prefer_tags=MEAL_PREFER_TAGS[req.meal] if req.meal else None,
                   exclude_ingredients=[to_key(e) for e in req.exclude if e.strip()] or None)
    staples = staples_arg(req.staples)
    res = index.search(products, staples=staples, max_missing=req.max_missing, top_k=req.top_k, **filters)
    buy = index.shopping(products, staples=staples, top_k=5, **filters)
    return RecipesResponse(
        recipes=[row_recipe(r) for _, r in res.recipes.iterrows()],
        n_candidates=res.n_candidates, n_cook_now=res.n_cook_now, kcal_range=filters["kcal_range"],
        buy_one=[Suggestion(item=item(k), n_recipes=int(v)) for k, v in buy.items()])


@app.post("/recipe/{recipe_id}", response_model=RecipeDetails)
def recipe(recipe_id: int, req: RecipesRequest):
    index: RecipeIndex = state["index"]
    if recipe_id not in state["row_of"]:
        raise HTTPException(404, "Рецепт не найден")
    row = state["row_of"][recipe_id]
    h, cov, cov_own, _, _, use = index.state([to_key(p) for p in req.products], staples_arg(req.staples))
    r = index.df.iloc[row]
    e = index.explain(row, h, cov, cov_own, use)
    base = to_recipe(r, e["used"], e["buy"], e["subs"])
    return RecipeDetails(**base.model_dump(), description=" ".join(str(r["description"]).split()),
                         ingredients=[Ingredient(en=i, ru=ru_name(i), key=k)
                                      for i, k in zip(r["ingredients"], index.ingredient_keys(row))],
                         steps=list(r["steps"]))


def rag_parts():
    """bge-m3 and Qwen are loaded on the first chat request (~10 GB of GPU memory)."""
    if not config.LLM_ENABLED:
        raise HTTPException(503, "Чат выключен (LLM_ENABLED=0)")
    from .rag import LocalLLM, SemanticIndex
    if "llm" not in state:
        enc = SemanticIndex.load_encoder(config.DEVICE)
        state["sem"] = SemanticIndex(np.load(config.EMBEDDINGS), enc)
        state["llm"] = LocalLLM(device=config.DEVICE)
    return state["sem"], state["llm"]


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    from .rag import answer
    products = [to_key(p) for p in req.products if p.strip()]
    if not products:
        raise HTTPException(422, "Добавьте хотя бы один продукт")
    with _rag_lock:                      # one generation at a time on the GPU
        sem, llm = rag_parts()
        out = answer(req.message, products, state["index"], sem, llm, daily_kcal=req.daily_kcal,
                     staples=staples_arg(req.staples), eaten_kcal=req.eaten_kcal, eaten_meals=req.eaten_meals)
    c, ans = out["choice"], out["llm"]
    recipe = None if c is None else row_recipe(c)
    shopping = [MissingItem(en=en, ru=ru) for en, ru in zip(out["shopping_list"], out.get("shopping_list_ru", []))]
    return ChatResponse(
        text=out["text"], recipe=recipe, title_ru=ans.title_ru if ans else None, why=ans.why if ans else None,
        steps=ans.steps if ans else [], grounded=out["grounded"], shopping_list=shopping,
        substitutions=[Substitution(missing=item(s.missing), use=MissingItem(en=s.use, ru=s.use))
                       for s in out["substitutions"]],
        meal=out["filters"].meal, filters=out["filters"].model_dump(), seconds=round(out["t_total"], 1))
