"""Hybrid thali system: image model + menu hint + one-tap check + nutrition with fibre.

Kept apart from thali/ so the original image-only pipeline and its results are unchanged.
decide.py holds the scoring rules; pipeline.py runs them on photos; compare.py measures them.
"""
from .decide import ASK_BELOW, CHOICES, MENU_PENALTY, decide, match_menu, probabilities

__all__ = ["ASK_BELOW", "CHOICES", "MENU_PENALTY", "decide", "match_menu", "probabilities"]
