# Fridge to Fork

Дипломный проект курса по Machine Learning — Наливайко Дарья.

Веб-приложение, которое по фотографии холодильника находит продукты (object detection), подбирает рецепты из имеющихся продуктов (RAG), показывает КБЖУ, предлагает замены отсутствующих продуктов и список того, что докупить.

## Как это работает

```
фото холодильника
   → detection-модель (fine-tuned YOLO) находит продукты
   → пользователь правит список + отмечает базовые продукты (соль, масло…)
   → поиск и ранжирование рецептов (Food.com) с учётом КБЖУ
   → LLM формирует ответ: рецепт, замены, что докупить
```

Пользователь также может написать запрос текстом («хочу что-то белковое на ужин») — LLM превращает его в фильтры для поиска.

## Структура

| Папка | Что внутри |
|---|---|
| `backend/` | FastAPI: `/recognize`, `/recipes`, `/chat` |
| `frontend/` | React + Vite + TypeScript |
| `notebooks/` | EDA, baseline, fine-tuning, оценка модели |
| `data/` | Датасеты (не в git, см. `data/README.md`) |
| `models/` | Веса моделей (не в git) |
| `docs/` | План, решения, материалы для диплома |

## Запуск

```bash
cp .env.example .env        # вписать ключ LLM
docker compose up --build
```

- Backend: http://localhost:8000/docs
- Frontend: http://localhost:5173

Frontend без Docker:

```bash
cd frontend && npm install && npm run dev
```

## Данные

- Детекция продуктов: датасет с Roboflow Universe (выбор — см. `docs/plan.md`)
- Рецепты и КБЖУ: Food.com Recipes and Interactions (Kaggle)
- Замены ингредиентов: Recipe1MSubs
- Пищевая ценность продуктов: USDA FoodData Central
- Собственный размеченный тестовый набор фото холодильника

## Лицензии

Ultralytics YOLO распространяется под AGPL-3.0. Лицензии датасетов указаны в `data/README.md`.
