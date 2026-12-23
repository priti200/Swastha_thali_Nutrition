# Nutrition table with fibre, and a review page for Amrita labels (23 Dec 2026)

Both are separate modules. The main pipeline (`thali/`, `data/dish_table.csv`, `config.yaml`) is unchanged,
so every earlier result still stands.

## 1. `nutrition_plus/`: five nutrients, fibre included

| | Old table (`dish_table.csv`) | New table (`nutrition_plus.csv`) |
|---|---|---|
| Nutrients | kcal, protein, carbs, fat | kcal, protein, carbs, fat, **fibre** |
| Amrita foods with calories (of 27) | 11 | **26** |
| Amrita foods with fibre (of 27) | 0 | **24** |
| WED classes covered (of 41) | 41 | 41 |

Rebuild: `python -m nutrition_plus.build_table --indb path/to/INDB.xlsx`.
Use: `NutritionTable().plate([("idli", 120), ("sambar", 150)])`, or `add_nutrition(result, table)` on a saved pipeline result.

**Sources.** 23 dishes come from the Indian Nutrient Databank (INDB, Vijayakumar et al. 2024); the rest are
kept from the old table, with fibre from USDA SR28 for four fruits and 0 g for curd. Milk, sweet corn and
tomato soup come from `external_values.csv`: the Amul Taaza toned milk label and two USDA FoodData Central
records (read through a mirror site, as the USDA pages did not load). These must still pass an energy check.
Every row lists its source and how close the match is (`exact`, `close`, `proxy`). Every row is marked
`needs_check` until a second person checks it.

**Two checks refuse bad databank rows**:
- 39 of 1,014 INDB rows (mostly soups) state energy that does not match their own protein, carbs and fat
  (for example, clear tomato soup: 80 kcal stated, 143 kcal computed).
- 131 rows have more than 35 g fat per 100 g. For vegetarian kofta curries, pakoras and vadas (about 60–76 g),
  this looks like all the frying oil being counted as eaten. Kofta curry therefore keeps the old generic curry value.

**Still missing (1 Amrita food):** generic "soup", because its type is unknown. Milk is a toned-milk proxy and
tomato soup a canned-soup proxy until the mess's milk and recipe are known.
A plate containing a missing food gets no total for that nutrient, rather than a total that quietly counts it as zero.

**Values that changed a lot from the old table** (kcal per 100 g, to check first):

| Dish | Old | New (INDB) |
|---|---|---|
| roti / phulka | 297 | 202 |
| dal | 110 | 62 |
| sambar | 65 | 97 |
| veg biryani | 109 | 175 |
| rice kheer / payasam | 120 | 75 |
| rajma | 126 | 144 |
| aloo curry | 120 | 90 |

The INDB recipes are from Indian cookery textbooks, not the Amrita mess, so these are estimates.
Mess recipes, when available, should replace them. The INDB repository states no licence. Confirm the
terms before publishing the derived table.

## 2. `label_review/`: review page for the draft Amrita labels

- `python -m label_review.make_sheet` makes `data/amrita/review/label_check.html` (git-ignored: it holds the photos).
  It shows each of the 30 unclear regions cropped with a yellow outline, the whole tray beside it,
  the model's first guess and the draft label. `--all` shows all 118.
- The reviewer confirms or retypes each name (a list of known names is offered) and presses
  **Download reviewed labels**. Progress is kept in the browser if the page is closed.
- `python -m label_review.apply_review label_review.csv --dry-run` lists the changes; without `--dry-run`
  it saves them to `data/amrita/reference_labels.csv` and marks those rows `reviewed`. It refuses rows that
  changed since the page was made, regions that do not exist, and names not written in lower case with hyphens.

After the review, rerun `test_menu_amrita.py` and `test_top3.py` so the Amrita figures in the proposal
no longer rest on draft labels.

## Tests

62 passed (46 earlier + 10 for `nutrition_plus` + 6 for `label_review`).
