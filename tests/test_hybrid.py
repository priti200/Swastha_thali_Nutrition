import csv

import numpy as np
import pytest

from hybrid.decide import decide, match_menu, probabilities, same_dish
from hybrid.pipeline import NOT_FOOD, confirm, totals
from nutrition_plus import NutritionTable
from nutrition_plus.build_table import FIELDS

LABELS = ["phulka", "dal", "sambar", "curd"]


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "plus.csv"
    rows = [("roti", "phulka", 200, 6, 36, 4, 6), ("dal", "", 60, 2.5, 6, 3, 1.6),
            ("sambar", "", 97, 3.4, 10.6, 4.4, 3.5), ("curd", "", 61, 3.5, 4.7, 3.3, 0),
            ("milk", "", "", "", "", "", "")]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for dish, aliases, *values in rows:
            writer.writerow({"dish": dish, "aliases": aliases,
                             **dict(zip(("kcal_per_100g", "protein_g", "carbs_g", "fat_g", "fibre_g"), values))})
    return NutritionTable(path)


def test_menu_names_match_model_labels_through_aliases(table):
    covered, unknown = match_menu(["Roti", "dal", "idli"], LABELS, same_dish(table))
    assert covered == {"phulka", "dal"} and unknown == ["idli"]


def test_menu_hint_lowers_off_menu_dishes_but_keeps_them_possible():
    logits = np.array([[2.0, 1.5, 0.0, 0.0]])
    plain = probabilities(logits, LABELS)
    hinted = probabilities(logits, LABELS, {"dal"}, penalty=2.0)
    assert plain.argmax() == 0 and hinted.argmax() == 1
    assert hinted[0, 0] > 0.05                       # still possible, not filtered out
    assert np.allclose(hinted.sum(axis=1), 1)


def test_no_menu_or_empty_menu_changes_nothing():
    logits = np.array([[0.3, 2.0, -1.0, 0.5]])
    assert np.allclose(probabilities(logits, LABELS, set()), probabilities(logits, LABELS))


def test_unsure_dishes_are_asked_about_never_dropped():
    probs = np.array([[0.9, 0.05, 0.03, 0.02], [0.4, 0.35, 0.2, 0.05]])
    sure, unsure = decide(probs, LABELS, ask_below=0.5, k=3)
    assert sure["status"] == "auto" and sure["dish"] == "phulka"
    assert unsure["status"] == "ask" and unsure["dish"] == "phulka"
    assert [c["dish"] for c in unsure["choices"]] == ["phulka", "dal", "sambar"]


def test_bad_logits_shape_is_refused():
    with pytest.raises(ValueError):
        probabilities(np.zeros((2, 3)), LABELS)


def item(dish, grams, status="auto", choices=("phulka", "dal", "sambar")):
    return {"dish": dish, "grams": grams, "status": status, "confidence": 0.4,
            "choices": [{"dish": c, "p": 0.3} for c in choices], "nutrition": {}}


def test_totals_use_best_guess_until_confirmed(table):
    items = [item("phulka", 100), item("dal", 100, "ask")]
    t = totals(items, table)
    assert t["totals"]["kcal"] == 260.0 and t["unconfirmed_items"] == [1]


def test_confirm_relabels_removes_and_recomputes(table):
    result = {"items": [item("phulka", 100), item("dal", 100, "ask"), item("curd", 50, "ask")]}
    result.update(totals(result["items"], table))
    out = confirm(result, {1: "sambar", "2": NOT_FOOD}, table)
    assert out["items"][1]["status"] == "confirmed" and out["items"][1]["picked_from_choices"]
    assert out["items"][2]["status"] == "removed"
    assert out["totals"]["kcal"] == 297.0 and out["totals"]["fibre_g"] == 9.5
    assert out["to_ask"] == [] and result["items"][1]["dish"] == "dal"   # original untouched


def test_typed_answer_outside_choices_and_unknown_food(table):
    result = {"items": [item("phulka", 100, "ask")]}
    out = confirm(result, {0: "milk"}, table)
    assert out["items"][0]["picked_from_choices"] is False
    assert out["totals"]["kcal"] is None and out["missing"]["kcal"] == ["milk"]
    with pytest.raises(ValueError):
        confirm(result, {5: "dal"}, table)
