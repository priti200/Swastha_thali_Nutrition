# Weight and calorie evaluation (5 December 2026)

First measurement of weight error against WED's weighed dishes. Ground-truth dish
masks and labels are used, so these numbers isolate the weight estimator from
detection and recognition errors. Calories use the same dish-table kcal/100 g for
prediction and truth, so calorie error here comes from weight error only.

Test set: all **48 WED test plates** (one view each, **545 weighed dishes**). None
of these plates were used to train or select the learned model (it used a
plate-disjoint 80/20 split of WED train). Reproduce with:

```powershell
python train_weight_estimator.py --wed ../datasets/WED --epochs 20 --out checkpoints/weight_resnet18
python evaluate_weights.py --wed ../datasets/WED --no-plate-detector --out outputs/weight_eval_final
```

| Estimator | Dish MAE | Median % error | Dishes within 20% | Plate kcal MAE | Plate kcal median % error |
|---|---:|---:|---:|---:|---:|
| Geometric (current pipeline) | 53.5 g | 48% | 21% | 449 kcal | 36% |
| Calibrated g/cm² per dish | 68.8 g | 50% | 21% | 674 kcal | 40% |
| **Learned ResNet18** | **21.0 g** | **18%** | **53%** | **117 kcal** | **11%** |

Scoring all 248 test views (2,788 dishes) gives the same picture: learned 20.4 g
MAE, 9% median plate-calorie error. The learned model's bias is -3 g per dish.
Its best validation MAE was 20.4 g (epoch 17 of 20); training MAE fell to 12.7 g,
so there is mild overfitting.

Per-dish MAE for the most common dishes (geometric → learned): curd 94 → 18 g,
steamed rice 55 → 42 g, sambar 73 → 18 g, non-spicy dal 64 → 27 g, phulka
69 → 21 g, watermelon 95 → 28 g. Papad is the one common dish where geometric
(4 g) beats learned (11 g). Rice remains the weakest large dish.

## Findings

1. **Alias bug in the geometric estimator.** It looks up depth/density with
   `resolve_aliases=False`, but most WED labels (steamed-rice, phulka, all dals,
   curries and sabzis) exist only as aliases, so they fall back to 1 cm × 1 g/cm³.
2. **Scale matters.** Without a plate reference, the first view of each plate (a
   closer shot) is over-estimated by about 35% by pixel-area methods; other views
   are within a few percent. This explains why the calibrated baseline loses.

## Limitations

- **Plate detection was not available for this run.** Windows Application Control
  blocked a DLL needed by `transformers`, so GroundingDINO could not run. Every
  image used the fallback scale (`--no-plate-detector`). The geometric and
  calibrated rows therefore do not reflect pipeline behaviour when a plate is
  found; rerun without the flag once the policy allows it. The learned model
  does not use the plate box, so its row is unaffected.
- Oracle masks: errors with predicted SAM2 masks will be larger. The learned
  model is trained on unmasked bounding-box crops; the pipeline's `Segment.crop`
  blacks out the background, so integration must use the same crop style.
- The learned model is not yet connected to `run_pipeline.py`.
