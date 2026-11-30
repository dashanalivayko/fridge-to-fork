from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    ChatRequest,
    ChatResponse,
    RecipesRequest,
    RecipesResponse,
    RecognizeResponse,
)

app = FastAPI(title="Fridge to Fork API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/recognize", response_model=RecognizeResponse)
async def recognize(image: UploadFile = File(...)) -> RecognizeResponse:
    # TODO: run the exported detector, map detector classes to recipe ingredients
    return RecognizeResponse(detections=[], ingredients=[])


@app.post("/recipes", response_model=RecipesResponse)
def recipes(request: RecipesRequest) -> RecipesResponse:
    # TODO: retrieve and rank recipes from the Food.com index
    return RecipesResponse(recipes=[])


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    # TODO: parse the free-text request with the LLM, retrieve recipes, generate answer
    return ChatResponse(answer="Not implemented yet")
