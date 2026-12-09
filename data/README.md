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
| ingredients_detection (SmartPantry, Roboflow Universe) | Детекция продуктов: обучение | CC BY 4.0 (проверить) |
| aicook v4, karel-cornelis-q2qqg/aicook-lcv4d (Roboflow Universe) → `raw/aicook/` | Детекция: внешний тест (только valid + test, train аугментирован) | MIT |
| Food in Fridge, tk-matima-unqyz/food-in-fridge-2slx4 (Roboflow Universe) → `raw/food_in_fridge/` | Детекция: дообучение и тест на чужих холодильниках (06c) | CC BY 4.0 |
| Fridge contents recognition v2a, recipe-recomendation-app/fridge-contence-recogniction (Roboflow Universe) → `raw/fridge_contents_v2a/` | Детекция: дообучение и тест на чужих холодильниках (06e) | CC BY 4.0 |
| Fridge object detection, computer-vision-flc0t/fridge-object-detection-ekeza (Roboflow Universe) → `raw/fridge_object_detection/` | Детекция: только тест, 43 фото (06e) | CC BY 4.0 |
| Fridge objects, fooddetection-essdj/fridge-objects v12 (Roboflow Universe) → `raw/fridge_objects/` | Детекция: упаковки (масло, молочка) и новый класс bacon, обучение и тест (06f) | CC BY 4.0 |
| Fridge products, detection-bvgyz/fridge-products v4 (Roboflow Universe) → `raw/fridge_products/` | Детекция: только тест, один холодильник (06f) | CC BY 4.0 |
| Recipe1MSubs, facebookresearch/gismo (`*_comments_subs.pkl`, `vocab_ingrs.pkl`) → `raw/recipe1msubs/` | Замены ингредиентов: граф замен для поиска (10) | CC BY-NC 4.0 |
| Food.com Recipes and Interactions (Kaggle) | Рецепты, КБЖУ, оценки | см. страницу на Kaggle |
| USDA FoodData Central | Пищевая ценность продуктов | CC0 |
| Собственные фото | Тест на реальном холодильнике | — |

## Сплиты

`data/splits/resplit_v1.csv` — раскладка картинок по train / valid / test после пересборки без утечки (ноутбук `03_resplit.ipynb`). Хранится в git, чтобы результаты были воспроизводимы.
