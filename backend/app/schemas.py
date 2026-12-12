from typing import Literal

from pydantic import BaseModel, Field

Meal = Literal["breakfast", "lunch", "dinner", "snack"]


class Detection(BaseModel):
    label: str
    label_ru: str
    confidence: float
    box: list[float]          # [x1, y1, x2, y2], pixels of the EXIF-rotated image


class Product(BaseModel):
    key: str                  # detector class or English ingredient
    name_ru: str
    confidence: float | None = None
    count: int = 1


class RecognizeResponse(BaseModel):
    width: int
    height: int
    mode: Literal["fridge", "table"]
    threshold: float
    detections: list[Detection]
    products: list[Product]


class VocabItem(BaseModel):
    key: str
    name_ru: str
    is_class: bool


class Profile(BaseModel):
    sex: Literal["female", "male"]
    age: float = Field(gt=0, lt=120)
    weight_kg: float = Field(gt=20, lt=400)
    height_cm: float = Field(gt=100, lt=250)
    activity: Literal["minimal", "light", "moderate", "high", "extreme"] = "light"
    goal: Literal["lose", "keep", "gain"] = "keep"


class NormResponse(BaseModel):
    daily_kcal: float
    meals: dict[str, tuple[float, float]]
    protein_g: float          # reference split of the daily norm: 25 % protein, 30 % fat, 45 % carbs
    fat_g: float
    carbs_g: float


class PantryItem(BaseModel):
    key: str
    name_ru: str
    group: Literal["staple", "pantry"]
    n_recipes: int            # Food.com recipes that use it


class RecipesRequest(BaseModel):
    products: list[str]
    staples: list[str] | None = None     # cabinet items the user has (keys from /pantry); None = all
    daily_kcal: float | None = None
    meal: Meal | None = None
    max_kcal: float | None = None
    min_protein_g: float | None = None
    max_minutes: int | None = None
    max_missing: int = Field(2, ge=0, le=5)
    exclude: list[str] = []
    top_k: int = Field(10, ge=1, le=200)   # the app's "Показать ещё" asks for 12 more each time
    eaten_kcal: float = 0                # today's diary: calories already eaten ...
    eaten_meals: list[Meal] = []         # ... and meals already logged


class MissingItem(BaseModel):
    en: str
    ru: str


class Substitution(BaseModel):
    missing: MissingItem
    use: MissingItem


class Recipe(BaseModel):
    id: int
    name: str
    minutes: int
    kcal: float
    protein_g: float
    fat_g: float
    carbs_g: float
    rating: float | None
    n_ratings: int
    n_ingredients: int
    n_used: int
    used: list[MissingItem] = []                 # the user's own products in the recipe
    missing: list[MissingItem]                   # to buy
    substitutions: list[Substitution] = []       # missing, but replaceable by what the user has


class Suggestion(BaseModel):
    item: MissingItem
    n_recipes: int


class RecipesResponse(BaseModel):
    recipes: list[Recipe]
    n_candidates: int
    n_cook_now: int
    kcal_range: tuple[float | None, float | None] | None
    buy_one: list[Suggestion]


class Ingredient(MissingItem):
    key: str        # name used in missing / substitutions: detector class ("tomato") or the string itself


class RecipeDetails(Recipe):
    description: str
    ingredients: list[Ingredient]
    steps: list[str]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    products: list[str]
    staples: list[str] | None = None
    daily_kcal: float | None = None
    eaten_kcal: float = 0
    eaten_meals: list[Meal] = []


class ChatResponse(BaseModel):
    text: str
    recipe: Recipe | None
    title_ru: str | None
    why: str | None
    steps: list[str]
    substitutions: list[Substitution]
    meal: Meal | None = None
    shopping_list: list[MissingItem]
    filters: dict
    grounded: bool | None
    seconds: float
