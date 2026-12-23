import csv

import pytest

from nutrition_plus import NutritionTable, add_nutrition
from nutrition_plus.build_table import FIELDS, build, indb_problems
from thali.nutrition import DishTable, dish_key


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "plus.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow({"dish": "idli", "aliases": "", "kcal_per_100g": 137.5, "protein_g": 4.6,
                         "carbs_g": 28.2, "fat_g": 0.3, "fibre_g": 2.3})
        writer.writerow({"dish": "roti", "aliases": "phulka", "kcal_per_100g": 202.3, "protein_g": 5.9,
                         "carbs_g": 35.6, "fat_g": 3.6, "fibre_g": ""})
        writer.writerow({"dish": "milk", "aliases": "", "kcal_per_100g": "", "protein_g": "",
                         "carbs_g": "", "fat_g": "", "fibre_g": "", "status": "missing"})
    return NutritionTable(path)


def test_portion_scales_and_includes_fibre(table):
    assert table.portion("Idli", 50) == {"kcal": 68.8, "protein_g": 2.3, "carbs_g": 14.1,
                                         "fat_g": 0.2, "fibre_g": 1.2}
    assert table.portion("phulka", 100)["kcal"] == 202.3


def test_plate_total_is_none_when_any_item_lacks_a_value(table):
    plate = table.plate([("idli", 100), ("roti", 100)])
    assert plate["totals"]["kcal"] == 339.8
    assert plate["totals"]["fibre_g"] is None
    assert plate["known_totals"]["fibre_g"] == 2.3
    assert plate["missing"]["fibre_g"] == ["roti"]


def test_unknown_and_missing_dishes_never_count_as_zero(table):
    plate = table.plate([("idli", 100), ("unknown", 80), ("milk", 150)])
    assert plate["totals"]["kcal"] is None
    assert plate["missing"]["kcal"] == ["unknown", "milk"]


def test_add_nutrition_leaves_the_original_result_alone(table):
    result = {"items": [{"dish": "idli", "grams": 100, "kcal": 1.0}]}
    out = add_nutrition(result, table)
    assert "nutrition_plus" not in result["items"][0]
    assert out["items"][0]["kcal"] == 1.0
    assert out["nutrition_plus"]["totals"]["fibre_g"] == 2.3


def test_duplicate_alias_is_rejected(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text("dish,aliases,kcal_per_100g,protein_g,carbs_g,fat_g,fibre_g\n"
                    "rice,steamed-rice,117,2.6,25.7,0.2,1.2\n"
                    "steamed rice,,117,2.6,25.7,0.2,1.2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        NutritionTable(path)


@pytest.mark.parametrize("entry,problem", [
    ({"kcal_per_100g": 80, "protein_g": 4.8, "carbs_g": 3.5, "fat_g": 12.2}, "does not match"),
    ({"kcal_per_100g": 671, "protein_g": 2.4, "carbs_g": 3.3, "fat_g": 72.1}, "frying oil"),
])
def test_databank_checks_catch_known_bad_rows(entry, problem):
    assert any(problem in text for text in indb_problems(entry))


def test_build_refuses_a_bad_databank_row_and_keeps_missing_blank(tmp_path):
    legacy_path = tmp_path / "old.csv"
    legacy_path.write_text("dish,kcal_per_100g,protein_g,carbs_g,fat_g,source\ncurd,61,3.5,4.7,3.3,old\n")
    legacy = DishTable(legacy_path)
    indb = {"GOOD": {"name": "Idli", "kcal_per_100g": 137.5, "protein_g": 4.6, "carbs_g": 28.2,
                     "fat_g": 0.3, "fibre_g": 2.3},
            "BAD": {"name": "Kofta", "kcal_per_100g": 671, "protein_g": 2.4, "carbs_g": 3.3,
                    "fat_g": 72.1, "fibre_g": 0.4}}
    spec = lambda dish, source, ref: {"dish": dish, "aliases": "", "source": source, "ref": ref,
                                      "match": "", "note": ""}
    rows = build(indb, [spec("idli", "indb", "GOOD"), spec("curd", "legacy", "curd"),
                        spec("milk", "missing", "")], legacy,
                 {dish_key("curd"): {"fibre_g": "0", "source": "dairy"}})
    assert [r["fibre_g"] for r in rows] == [2.3, 0.0, None]
    assert rows[2]["kcal_per_100g"] is None and rows[2]["status"] == "missing"
    with pytest.raises(ValueError, match="refused"):
        build(indb, [spec("kofta-curry", "indb", "BAD")], legacy, {})


def test_shipped_table_covers_every_amrita_label():
    table = NutritionTable()
    with open("data/amrita/reference_labels.csv", newline="", encoding="utf-8") as handle:
        labels = {row["label"] for row in csv.DictReader(handle)} - {"skip"}
    assert all(table.get(label) is not None for label in labels)


def test_external_values_are_used_and_checked(tmp_path):
    legacy_path = tmp_path / "old.csv"
    legacy_path.write_text("dish,kcal_per_100g,protein_g,carbs_g,fat_g,source\ncurd,61,3.5,4.7,3.3,old\n")
    legacy = DishTable(legacy_path)
    spec = {"dish": "sweet-corn", "aliases": "", "source": "external", "ref": "sweet-corn", "match": "", "note": ""}
    good = {"sweet-corn": {"kcal_per_100g": "96", "protein_g": "3.41", "carbs_g": "21.0", "fat_g": "1.5",
                           "fibre_g": "2.4", "source": "USDA FDC 169999"}}
    row = build({}, [spec], legacy, {}, good)[0]
    assert row["fibre_g"] == 2.4 and row["source"] == "USDA FDC 169999"
    bad = {"sweet-corn": {**good["sweet-corn"], "kcal_per_100g": "300"}}
    with pytest.raises(ValueError, match="refused"):
        build({}, [spec], legacy, {}, bad)
