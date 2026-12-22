"""Nutrition with fibre, kept apart from the main pipeline (see build_table.py and table.py)."""
from .table import NutritionTable, add_nutrition

__all__ = ["NutritionTable", "add_nutrition"]
