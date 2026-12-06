"""Russian names of the detector classes and a Russian -> English lookup for products typed by hand."""

from .ingredients_ru import RU

CLASS_RU = {
    "anchovy": "анчоусы", "banana": "бананы", "bean_curd": "тофу", "beans": "стручковая фасоль",
    "beef": "говядина", "bell_pepper": "болгарский перец", "bok_choy": "бок-чой", "broccoli": "брокколи",
    "butter": "сливочное масло", "cabbage": "капуста", "carrot": "морковь", "cauliflower": "цветная капуста",
    "celery": "сельдерей", "cheese": "сыр", "chicken": "курица", "chili_pepper": "перец чили",
    "cilantro": "кинза", "cucumber": "огурцы", "egg": "яйца", "eggplant": "баклажан", "fish": "рыба",
    "garlic": "чеснок", "ginger": "имбирь", "green_onion": "зелёный лук", "lemon": "лимон",
    "lettuce": "листовой салат", "lime": "лайм", "mango": "манго", "mushroom": "грибы", "mutton": "баранина",
    "noodles": "лапша", "okra": "бамия", "onion": "лук", "orange": "апельсины", "pandan_leaves": "листья пандана",
    "peanut": "арахис", "pork": "свинина", "potato": "картофель", "prawn": "креветки", "pumpkin": "тыква",
    "radish": "редис", "rice": "рис", "tomato": "помидоры", "tomato_paste": "томатная паста",
    "zucchini": "кабачок", "milk": "молоко", "yoghurt": "йогурт", "apple": "яблоки", "strawberry": "клубника",
    "bread": "хлеб", "ham": "ветчина", "cream": "сливки", "avocado": "авокадо", "blueberry": "черника",
    "bacon": "бекон",
}

# extra spellings people type; values are detector classes or Food.com ingredient strings
EXTRA_RU = {
    "яйцо": "egg", "яблоко": "apple", "банан": "banana", "апельсин": "orange", "огурец": "cucumber",
    "помидор": "tomato", "томат": "tomato", "картошка": "potato", "масло сливочное": "butter",
    "масло": "butter", "кура": "chicken", "куриное филе": "chicken", "фарш": "ground beef",
    "сметана": "sour cream", "творог": "cottage cheese", "кефир": "buttermilk", "сосиски": "sausage",
    "колбаса": "sausage", "лосось": "salmon", "тунец": "tuna", "макароны": "pasta", "гречка": "buckwheat",
    "овсянка": "rolled oats", "мука": "flour", "сахар": "sugar", "соль": "salt", "кабачки": "zucchini",
    "перец": "bell_pepper", "салат": "lettuce", "зелень": "fresh parsley", "укроп": "fresh dill",
}


def build_lookup() -> dict[str, str]:
    """Russian name (lower case) -> class key or English ingredient. Class names win over the dictionary."""
    out: dict[str, str] = {}
    for en, ru in RU.items():
        out.setdefault(ru.lower(), en)
    out.update({k: v for k, v in EXTRA_RU.items()})
    out.update({ru.lower(): key for key, ru in CLASS_RU.items()})
    return out


def ru_name(item: str) -> str:
    return CLASS_RU.get(item) or RU.get(item) or item


# staples / pantry keywords from data/processed/staples.json (what is kept in the kitchen cabinet)
PANTRY_RU = {
    "salt": "соль", "pepper": "чёрный перец", "water": "вода", "oil": "растительное масло", "sugar": "сахар",
    "flour": "мука", "baking powder": "разрыхлитель", "baking soda": "сода", "vinegar": "уксус",
    "vanilla": "ваниль", "cinnamon": "корица", "paprika": "паприка", "cumin": "зира", "oregano": "орегано",
    "nutmeg": "мускатный орех", "cayenne": "кайенский перец", "chili powder": "молотый чили",
    "garlic powder": "сушёный чеснок", "onion powder": "сушёный лук", "cornstarch": "крахмал",
    "red pepper flake": "хлопья красного перца", "soy sauce": "соевый соус",
    "worcestershire sauce": "вустерширский соус", "mustard": "горчица", "ketchup": "кетчуп",
    "mayonnaise": "майонез", "honey": "мёд", "tomato sauce": "томатный соус", "hot sauce": "острый соус",
    "broth": "бульон", "stock": "бульон (концентрат)", "bouillon": "бульонные кубики", "walnut": "грецкие орехи",
    "pecan": "пекан", "almond": "миндаль", "raisin": "изюм", "breadcrumb": "панировочные сухари",
    "cocoa": "какао", "chocolate chip": "шоколадные капли", "maple syrup": "кленовый сироп",
    "lemon pepper": "лимонный перец", "bay leaf": "лавровый лист", "thyme": "тимьян", "basil": "базилик",
    "rosemary": "розмарин", "ginger powder": "молотый имбирь", "curry powder": "карри", "wine": "вино",
    "shortening": "кулинарный жир", "salsa": "сальса", "ground clove": "молотая гвоздика", "nut": "орехи",
}
