from pydantic import BaseModel


class Detection(BaseModel):
    label: str
    confidence: float
    # [x1, y1, x2, y2] in pixels of the original image
    box: list[float]


class RecognizeResponse(BaseModel):
    detections: list[Detection]
    ingredients: list[str]


class Nutrition(BaseModel):
    calories: float
    protein_g: float
    fat_g: float
    carbs_g: float


class RecipesRequest(BaseModel):
    ingredients: list[str]
    staples: list[str] = []
    max_calories: float | None = None
    min_protein_g: float | None = None
    top_k: int = 5


class Recipe(BaseModel):
    id: int
    name: str
    ingredients: list[str]
    missing: list[str]
    nutrition: Nutrition | None = None
    rating: float | None = None
    score: float


class RecipesResponse(BaseModel):
    recipes: list[Recipe]


class ChatRequest(BaseModel):
    message: str
    ingredients: list[str] = []
    staples: list[str] = []


class ChatResponse(BaseModel):
    answer: str
    recipes: list[Recipe] = []
    shopping_list: list[str] = []
