# Данные

Сами данные не хранятся в git. Скачать и положить так:

```
data/
  raw/
    detection/      # датасет детекции с Roboflow Universe (формат YOLO)
    foodcom/        # RAW_recipes.csv, RAW_interactions.csv
    recipe1msubs/   # пары замен ингредиентов
    usda/           # USDA FoodData Central
  own_photos/       # собственные фото холодильника + разметка
  processed/        # то, что готовят ноутбуки (индекс рецептов, маппинги)
```

## Источники

| Датасет | Для чего | Лицензия |
|---|---|---|
| ingredients_detection / aicook / object-fridge-items (Roboflow Universe) | Детекция продуктов | CC BY 4.0 (проверить у выбранного) |
| Food.com Recipes and Interactions (Kaggle) | Рецепты, КБЖУ, оценки | см. страницу на Kaggle |
| Recipe1MSubs | Замены ингредиентов | см. репозиторий авторов |
| USDA FoodData Central | Пищевая ценность продуктов | CC0 |
| Собственные фото | Тест на реальном холодильнике | — |

## Сплиты

`data/splits/resplit_v1.csv` — раскладка картинок по train / valid / test после пересборки без утечки (ноутбук `03_resplit.ipynb`). Хранится в git, чтобы результаты были воспроизводимы.
