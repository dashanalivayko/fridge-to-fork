"""Recipe search over the Food.com index built in notebooks/07_recipes_prep.ipynb.

The user has a list of products (detector classes plus anything typed by hand) and a set of
staples / pantry items. For every recipe we count what is missing, keep recipes that need at most
`max_missing` purchases and fit the calorie / protein limits, and rank them:
fewer purchases first, then more of the user's products used, then a smoothed rating.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

# --- calorie norm --------------------------------------------------------------------------------

ACTIVITY = {"minimal": 1.2, "light": 1.375, "moderate": 1.55, "high": 1.725, "extreme": 1.9}
GOAL = {"lose": 0.85, "keep": 1.0, "gain": 1.10}
MEAL_SHARE = {"breakfast": 0.25, "lunch": 0.35, "dinner": 0.30, "snack": 0.10}
# Food.com tags that do not fit the meal
MEAL_EXCLUDE_TAGS = {"breakfast": ["beverages", "cocktails"], "lunch": ["desserts", "beverages", "cocktails"],
                     "dinner": ["desserts", "beverages", "cocktails"], "snack": ["cocktails"]}


def daily_calories(sex: str, age: float, weight_kg: float, height_cm: float,
                   activity: str = "light", goal: str = "keep") -> float:
    """Mifflin-St Jeor resting energy x activity factor x goal factor, kcal per day."""
    bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + (5 if sex == "male" else -161)
    return bmr * ACTIVITY[activity] * GOAL[goal]


def meal_calories(daily_kcal: float, meal: str, tolerance: float = 0.15) -> tuple[float, float]:
    """Calorie window for one portion of the given meal: share of the daily norm +- tolerance."""
    target = daily_kcal * MEAL_SHARE[meal]
    return target * (1 - tolerance), target * (1 + tolerance)


# --- word normalisation: must match notebooks/07_recipes_prep.ipynb ------------------------------

IRREGULAR = {"leaves": "leaf", "halves": "half", "loaves": "loaf"}


def words(s: str) -> tuple[str, ...]:
    out = []
    for w in re.findall(r"[a-z]+", s.lower()):
        if w in IRREGULAR:
            w = IRREGULAR[w]
        elif w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("oes"):
            w = w[:-2]
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        out.append(w)
    return tuple(out)


def contains(ws: tuple[str, ...], p: tuple[str, ...]) -> bool:
    return any(ws[i:i + len(p)] == p for i in range(len(ws) - len(p) + 1))


# --- index ---------------------------------------------------------------------------------------

@dataclass
class SearchResult:
    recipes: pd.DataFrame        # top_k rows, best first
    n_candidates: int            # recipes that passed all filters
    n_cook_now: int              # of them, nothing to buy


class RecipeIndex:
    """Sparse "recipe x ingredient" matrices; one search is two sparse mat-vec products."""

    PRIOR_RATING, PRIOR_WEIGHT = 4.6, 5     # Bayesian smoothing of the 1-5 star rating

    def __init__(self, recipes: pd.DataFrame, staples: list[str], pantry: list[str], classes: list[str]):
        self.df = recipes.reset_index(drop=True)
        self.df["name"] = self.df["name"].str.split().str.join(" ")
        self.classes = list(classes)
        self.staples, self.pantry = list(staples), list(pantry)
        cls_id = {c: i for i, c in enumerate(self.classes)}
        n = len(self.df)

        # detector classes: multi-hot (recipes x classes)
        rows = [r for r, lst in enumerate(self.df["classes"]) for _ in lst]
        cols = [cls_id[c] for lst in self.df["classes"] for c in lst]
        self.C = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(self.classes)))

        # everything else (staples, pantry, other) over one vocabulary of ingredient strings
        aux = [list(a) + list(b) + list(c) for a, b, c in zip(self.df["staples"], self.df["pantry"], self.df["other"])]
        self.vocab = sorted({i for lst in aux for i in lst})
        self.vid = {v: i for i, v in enumerate(self.vocab)}
        rows = [r for r, lst in enumerate(aux) for _ in lst]
        cols = [self.vid[i] for lst in aux for i in lst]
        self.A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(self.vocab)))
        self.vocab_words = [words(v) for v in self.vocab]
        # every ingredient string (for exclusions such as "no mushrooms")
        self.all_ingr = sorted({i for lst in self.df["ingredients"] for i in lst})
        aid = {v: i for i, v in enumerate(self.all_ingr)}
        rows = [r for r, lst in enumerate(self.df["ingredients"]) for _ in lst]
        cols = [aid[i] for lst in self.df["ingredients"] for i in lst]
        self.F = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(self.all_ingr)))
        self.all_words = [words(v) for v in self.all_ingr]
        # staple / pantry keyword -> vocabulary entries that contain it
        self.keyword_hits = {k: np.array([contains(w, words(k)) for w in self.vocab_words])
                             for k in self.staples + self.pantry}

        r = self.df["rating"].fillna(self.PRIOR_RATING).to_numpy()
        m = self.df["n_ratings"].to_numpy()
        self.bayes = (self.PRIOR_WEIGHT * self.PRIOR_RATING + r * m) / (self.PRIOR_WEIGHT + m)
        self._tag_cache: dict[str, np.ndarray] = {}

    def has_tag(self, tag: str) -> np.ndarray:
        if tag not in self._tag_cache:
            self._tag_cache[tag] = np.array([tag in t for t in self.df["tags"]])
        return self._tag_cache[tag]

    @classmethod
    def from_files(cls, recipes_pkl: str | Path, staples_json: str | Path) -> "RecipeIndex":
        lists = json.loads(Path(staples_json).read_text())
        return cls(pd.read_pickle(recipes_pkl), lists["staples"], lists["pantry"], lists["classes"])

    def _have(self, products: list[str], staples: list[str] | None):
        """Split the user's products into detector classes and free-text extras; build coverage vectors."""
        h = np.zeros(len(self.classes), np.float32)
        cov = np.zeros(len(self.vocab), bool)
        for p in products:
            key = p.strip().lower().replace(" ", "_")
            if key in self.classes:
                h[self.classes.index(key)] = 1
            elif p.strip():
                pw = words(p)
                cov |= np.array([contains(w, pw) for w in self.vocab_words])
        for k in (self.staples + self.pantry if staples is None else staples):
            if k in self.keyword_hits:
                cov |= self.keyword_hits[k]
        return h, cov

    def counts(self, products: list[str], staples: list[str] | None = None):
        """Per recipe: number of missing ingredients and number of the user's detector classes used."""
        h, cov = self._have(products, staples)
        n_used = self.C @ h
        n_missing = (self.C @ (1 - h)) + (self.A @ (~cov).astype(np.float32))
        return n_missing.astype(int), n_used.astype(int), h, cov

    def excluded(self, items: list[str]) -> np.ndarray:
        """Recipes with any ingredient that contains one of the items, e.g. "mushroom" or "pork"."""
        cols = [j for j, w in enumerate(self.all_words) if any(contains(w, words(i)) for i in items if words(i))]
        if not cols:
            return np.zeros(len(self.df), bool)
        return np.asarray(self.F[:, cols].sum(axis=1)).ravel() > 0

    def _mask(self, n_missing, n_used, max_missing, min_used, kcal_range, min_protein_g, max_minutes,
              min_ingredients, exclude_tags=None, exclude_ingredients=None):
        df = self.df
        m = (n_missing <= max_missing) & (n_used >= min_used) & (df["n_ingredients"].to_numpy() >= min_ingredients)
        if kcal_range is not None:
            lo, hi = kcal_range
            m &= (df["kcal"].to_numpy() >= (lo or 0)) & (df["kcal"].to_numpy() <= (hi or np.inf))
        if min_protein_g is not None:
            m &= df["protein_g"].to_numpy() >= min_protein_g
        if max_minutes is not None:
            m &= df["minutes"].to_numpy() <= max_minutes
        for tag in exclude_tags or []:
            m &= ~self.has_tag(tag)
        if exclude_ingredients:
            m &= ~self.excluded(exclude_ingredients)
        return m

    def missing_items(self, row: int, h: np.ndarray, cov: np.ndarray) -> list[str]:
        r = self.df.iloc[row]
        miss = [c for c in r["classes"] if not h[self.classes.index(c)]]
        miss += [i for i in list(r["staples"]) + list(r["pantry"]) + list(r["other"]) if not cov[self.vid[i]]]
        return miss

    def search(self, products: list[str], staples: list[str] | None = None, max_missing: int = 2,
               kcal_range: tuple[float | None, float | None] | None = None, min_protein_g: float | None = None,
               max_minutes: int | None = None, min_used: int = 1, min_ingredients: int = 3,
               exclude_tags: list[str] | None = None, exclude_ingredients: list[str] | None = None,
               top_k: int = 5, rank_by: np.ndarray | None = None) -> SearchResult:
        """staples=None means the user has every staple and pantry item.
        rank_by: optional per-recipe relevance (e.g. semantic similarity to the user's wish); when given,
        candidates are ranked by rank_by - 0.03 * n_missing instead of the default order."""
        n_missing, n_used, h, cov = self.counts(products, staples)
        mask = self._mask(n_missing, n_used, max_missing, min_used, kcal_range, min_protein_g, max_minutes,
                          min_ingredients, exclude_tags, exclude_ingredients)
        idx = np.flatnonzero(mask)
        # lexicographic: fewer purchases, then more of the user's products, then rating (bayes in [1, 5])
        if rank_by is None:
            score = -100.0 * n_missing[idx] + 5.0 * n_used[idx] + self.bayes[idx]
        else:
            score = rank_by[idx] - 0.03 * n_missing[idx]
        top = idx[np.argsort(-score, kind="stable")[:top_k]]
        top_score = score[np.argsort(-score, kind="stable")[:top_k]]
        out = self.df.iloc[top][["id", "name", "minutes", "n_ingredients", "ingredients", "kcal", "protein_g",
                                 "fat_g", "carbs_g", "rating", "n_ratings"]].copy()
        out["n_missing"], out["n_used"] = n_missing[top], n_used[top]
        out["missing"] = [self.missing_items(r, h, cov) for r in top]
        out["score"] = top_score
        out["row"] = top                    # position in self.df
        return SearchResult(out.reset_index(drop=True), len(idx), int((n_missing[idx] == 0).sum()))

    def shopping(self, products: list[str], staples: list[str] | None = None, top_k: int = 5,
                 **filters) -> pd.Series:
        """Which single purchase unlocks the most recipes (recipes missing exactly that one item)."""
        n_missing, n_used, h, cov = self.counts(products, staples)
        mask = self._mask(n_missing, n_used, 1, filters.get("min_used", 1), filters.get("kcal_range"),
                          filters.get("min_protein_g"), filters.get("max_minutes"), filters.get("min_ingredients", 3),
                          filters.get("exclude_tags"), filters.get("exclude_ingredients"))
        one = np.flatnonzero(mask & (n_missing == 1))
        items = [self.missing_items(r, h, cov)[0] for r in one]
        return pd.Series(items, dtype=str).value_counts().head(top_k)
