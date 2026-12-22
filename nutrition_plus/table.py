"""Read data/nutrition_plus.csv and work out portion and plate nutrition, fibre included.

Separate from thali/nutrition.py on purpose: the main pipeline still uses data/dish_table.csv.
Use add_nutrition() to put these values on a saved pipeline result instead.
"""
import csv
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from thali.nutrition import dish_key, nonnegative

NUTRIENTS = {"kcal": "kcal_per_100g", "protein_g": "protein_g", "carbs_g": "carbs_g",
             "fat_g": "fat_g", "fibre_g": "fibre_g"}


def _round(value):
    return float(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "nutrition_plus.csv"


class NutritionTable:
    def __init__(self, path=DEFAULT_PATH):
        self.rows, self.aliases = {}, {}
        with open(path, newline="", encoding="utf-8-sig") as handle:
            for raw in csv.DictReader(handle):
                key = dish_key(raw["dish"])
                if key in self.rows or key in self.aliases:
                    raise ValueError(f"Duplicate dish: {raw['dish']}")
                row = dict(raw)
                for column in NUTRIENTS.values():
                    row[column] = nonnegative(raw[column], column) if raw[column] != "" else None
                self.rows[key] = row
                for alias in filter(None, raw["aliases"].split("|")):
                    alias_key = dish_key(alias)
                    if alias_key in self.rows or alias_key in self.aliases:
                        raise ValueError(f"Duplicate alias: {alias}")
                    self.aliases[alias_key] = key
        if set(self.aliases) & set(self.rows):
            raise ValueError("An alias collides with a dish name")

    def get(self, dish):
        key = dish_key(dish)
        return self.rows.get(self.aliases.get(key, key))

    def portion(self, dish, grams):
        """Nutrients for one portion; None where the value is unknown."""
        grams = nonnegative(grams, "grams")
        row = self.get(dish)
        return {name: None if row is None or row[column] is None else _round(row[column] * grams / 100)
                for name, column in NUTRIENTS.items()}

    def plate(self, items):
        """Totals for (dish, grams) pairs. A total is None unless every item has that nutrient."""
        portions = [self.portion(dish, grams) for dish, grams in items]
        result = {"items": [{"dish": dish, "grams": grams, **p} for (dish, grams), p in zip(items, portions)],
                  "totals": {}, "known_totals": {}, "missing": {}}
        for name in NUTRIENTS:
            known = [p[name] for p in portions if p[name] is not None]
            result["known_totals"][name] = _round(sum(known))
            result["totals"][name] = result["known_totals"][name] if len(known) == len(portions) else None
            result["missing"][name] = [dish for (dish, _), p in zip(items, portions) if p[name] is None]
        return result


def add_nutrition(result, table):
    """Copy of a saved pipeline result with this table's five nutrients added under 'nutrition_plus'.

    Items named "unknown" have no values, so plate totals stay None until they are named.
    """
    result = deepcopy(result)
    plate = table.plate([(item["dish"], item["grams"]) for item in result["items"]])
    for item, portion in zip(result["items"], plate["items"]):
        item["nutrition_plus"] = {name: portion[name] for name in NUTRIENTS}
    result["nutrition_plus"] = {key: plate[key] for key in ("totals", "known_totals", "missing")}
    return result
