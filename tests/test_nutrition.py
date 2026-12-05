import csv
import math

import pytest

from thali.nutrition import DishTable, nutrition_summary, recipe_row, recalculate_result


@pytest.fixture
def table(tmp_path):
    path = tmp_path / 'foods.csv'
    path.write_text('dish,kcal_per_100g,protein_g,carbs_g,fat_g,aliases,source\n'
                    'rice,130,2.7,28,0.3,steamed-rice,test fixture\n'
                    'oil,900,0,0,100,,test fixture\n'
                    'partial,100,,,,,test fixture\n')
    return DishTable(path)


def test_portion_scaling_and_normalized_aliases(table):
    assert table.nutrition(' STEAMED_RICE ', 150) == {
        'kcal': 195.0, 'protein_g': 4.1, 'carbs_g': 42.0, 'fat_g': 0.5}
    assert table.describe('steamed rice')['reference_dish'] == 'rice'
    assert table.nutrition('rice', 0)['kcal'] == 0


@pytest.mark.parametrize('grams', [-1, math.nan, math.inf, True])
def test_invalid_weights_are_rejected(table, grams):
    with pytest.raises(ValueError, match='finite nonnegative'):
        table.nutrition('rice', grams)


def test_missing_data_is_not_zero_and_totals_are_partial(table):
    items = [{'grams': 100, **table.nutrition('rice', 100)},
             {'grams': 50, **table.nutrition('unlisted', 50)}]
    summary = nutrition_summary(items)
    assert summary['totals']['grams'] == 150
    assert summary['totals']['kcal'] is None
    assert summary['known_totals']['kcal'] == 130
    assert summary['nutrition_coverage']['kcal'] == {'known_items': 1, 'total_items': 2, 'complete': False}
    assert nutrition_summary([])['totals']['kcal'] == 0
    partial = nutrition_summary([{'grams': 100, **table.nutrition('partial', 100)}])
    assert partial['totals']['kcal'] == 100
    assert partial['totals']['protein_g'] is None


def test_measured_weights_recalculate_without_mutating_input(table):
    original = {'items': [{'dish': 'rice', 'grams': 20, 'kcal': 26}]}
    result = recalculate_result(original, table, {'0': 150})
    assert result['items'][0]['weight_source'] == 'measured'
    assert result['totals']['kcal'] == 195
    assert original['items'][0]['grams'] == 20
    with pytest.raises(ValueError, match='indices'):
        recalculate_result(original, table, {'1': 100})


def test_recipe_calories_include_oil_and_use_final_cooked_weight(table):
    recipe = {'dish': 'example', 'cooked_weight_g': 200,
              'ingredients': [{'food': 'rice', 'grams': 100}, {'food': 'oil', 'grams': 10}]}
    row = recipe_row(recipe, table)
    assert row['kcal_per_100g'] == 110  # (130 + 90) / 200 * 100
    assert row['fat_g'] == 5.15
    assert row['status'] == 'recipe_estimate'
    recipe['cooked_weight_g'] = 0
    with pytest.raises(ValueError, match='positive cooked yield'):
        recipe_row(recipe, table)


def test_recipe_rejects_unknown_ingredient_and_preserves_missing_macros(table):
    recipe = {'dish': 'test', 'cooked_weight_g': 100,
              'ingredients': [{'food': 'absent', 'grams': 100}]}
    with pytest.raises(ValueError, match='Unknown recipe ingredient'):
        recipe_row(recipe, table)
    recipe['ingredients'][0]['food'] = 'partial'
    assert recipe_row(recipe, table)['protein_g'] == ''


def test_duplicate_aliases_and_negative_nutrients_rejected(tmp_path):
    path = tmp_path / 'bad.csv'
    path.write_text('dish,kcal_per_100g,protein_g,carbs_g,fat_g,aliases\na,1,0,0,0,rice\nb,2,0,0,0,rice\n')
    with pytest.raises(ValueError, match='Duplicate nutrition alias'):
        DishTable(path)
    path.write_text('dish,kcal_per_100g,protein_g,carbs_g,fat_g\na,-1,0,0,0\n')
    with pytest.raises(ValueError, match='finite nonnegative'):
        DishTable(path)
