# "Unknown" dish threshold, learned weights in the pipeline, draft Amrita labels (20 December 2026)

Three changes were made to `config.yaml`, the default configuration:

1. The linear recognition head now reports **"unknown"** when its top probability is
   below **0.5**. An unknown region gets no calories, and the plate total is then shown
   as a known subtotal with its coverage (for example, 5 of 12 regions).
2. The learned ResNet18 weight model replaces the geometric estimate in the pipeline.
   Touching regions with the same dish name are weighed together.
3. The Amrita labelling sheet was pre-filled with draft labels for review.

## 1. "Unknown" threshold

### Method

`tune_rejection.py` applies the head to cached embeddings and scores each threshold
with the usual protocol (correct label and mask IoU >= 0.5, matched one-to-one).

- **Abstention:** an "unknown" region is not counted as a prediction. If it covers a
  real dish, that dish counts as missed.
- **Localization:** still measured on every region.
- **Selection:** the threshold was chosen on the 12 development plates only. The 36
  test plates were then scored once.

On development, F1 was highest (79.6%) at both 0.35 and 0.50. The tie went to 0.50:
it has higher precision, and the Amrita photos (section 1.3) need the stronger cut.

### WED results

| | Dev, no threshold | Dev, threshold 0.5 | Test, no threshold | Test, threshold 0.5 |
|---|---:|---:|---:|---:|
| Correctly named and localized | 116 / 138 | 107 / 138 | 335 / 407 | 320 / 407 |
| Predictions (excluding unknown) | 158 | 131 | 483 | 418 |
| Precision | 73.4% | 81.7% | 69.4% | **76.6%** |
| Recall | 84.1% | 77.5% | 82.3% | 78.6% |
| F1 | 78.4% | 79.6% | 75.3% | **77.6%** |
| Regions reported unknown | 0 | 27 / 158 | 0 | 65 / 483 |
| Localization recall | 89.1% | 89.1% | 88.0% | 88.0% |

The end-to-end test run with `config.yaml` reproduced the cached-sweep figures exactly
(320 / 418 / 407).

WED contains only the 41 trained dishes, so these figures show what the threshold
costs: some correct dishes are lost (recall falls 3.7 points). They cannot show what
it gains on dishes the model has never seen. The same 36 test plates have been used in
earlier reports, so this is a repeat evaluation, not a new holdout.

### Amrita photos (no labels yet, visual check)

These are the same 15 reference photos used on 18 December. Of the 75 regions of
15 g or more, 52 become unknown.

| Regions | Count | What they are (visual reading) |
|---|---:|---|
| Rejected, wrong label before | ~35 | Tea, tomato soup, idli, chana, sweet corn, paneer, Marie biscuit packets, sauce sachets, a stirrer, porridge, melon, salad pieces labelled banana |
| Rejected, correct label before | ~15 | Mostly the green sealed curd cups (confidence 0.24-0.45), plus some dal and rice |
| Kept and correct | ~10 | Phulka (5/5 trays, 0.88-0.97), plain rice, yellow dal, aloo curry, rajma |
| Kept and still wrong | ~6 | Semiya upma as biryani, a soup as rajma, cucumber salad as beetroot poriyal, a milk mug as curd, kofta curry as rajma, sambar as salan |
| Kept, unclear | ~7 | White cups (buttermilk or curd?), orange curries |

The threshold removes most of the invented calorie labels, but not all. The curd
cups that it now loses need Amrita training labels (section 3).

## 2. Learned weight model in the pipeline

`LearnedWeightEstimator` (`thali/estimation.py`) loads
`checkpoints/weight_resnet18/best.pt`. `evaluate_weights.py` now uses the same wrapper.
Rerunning it reproduced the 5 December result on WED test with ground-truth masks:

| | Geometric | Learned |
|---|---:|---:|
| Mean error per dish | 53.5 g | **21.0 g** |
| Plate calorie error | 449 kcal | **117 kcal** |

If the checkpoint is missing, the pipeline falls back to the geometric estimate. The
estimator used is recorded per dish in `weight_source`.

### Problem found on Amrita: split dishes

GroundedSAM2 splits salad and fruit bowls into 5-10 pieces. The weight model predicts a
typical portion from how a crop looks, so every piece received a full salad portion.
One tray's eight salad pieces totalled about 495 g.

WED never shows this, because each WED dish is a single region. The model is accurate
on small WED dishes too (dishes under 20 g: mean prediction 19 g).

**Fix:** touching regions (within 5 px) with the same dish name are weighed as one
dish, and the grams are shared out by area (`fragment_groups`,
`thali/postprocessing.py`). "Unknown" regions are never grouped. For the geometric
estimate this gives the same result as before. That tray's salad is now 90 g in total.

**Still overestimated:**

- Kofta balls whose gravy received a different label get 53-95 g each.
- A small phulka piece that does not touch the main phulka gets 61 g.

There are no weighed portions for Amrita, so the new gram values cannot be scored.
Tray weights are generally higher than before: the geometric estimate gave
phulka about 200 g and curd cups 216-250 g; the learned model gives 105-146 g and
106-156 g respectively.

## 3. Draft Amrita labels (preview only)

`data/amrita/reference_labels.csv` now holds a draft label for all 118 regions in the
15 reference photos, read from contact sheets of the masked regions. 30 rows are marked
`check=yes` where the dish was unclear (white cups, orange and brown curries, porridge).
21 regions are `skip` (sachets, stirrers, packet print, cup rims, very small pieces).

- 11 labels reuse WED dish names: aloo-curry, curd, kofta-curry, muskmelon,
  non-spicy-dal, phulka, rajma, salad, sambar, steamed-rice, veg-pulao.
- 16 are new: beans-aloo-sabzi, buttermilk, chana, green-vegetable-sabzi, idli,
  jeera-rice, marie-biscuit, milk, mixed-veg-curry, paneer, porridge, semiya-upma, soup,
  sweet-corn, tea, tomato-soup.

**These labels must be reviewed before use.** A preview run of
`propagate_amrita_labels.py` and `train_amrita_head.py` on the drafts gave the
following. Outputs are in `outputs/draft_preview/`; the default head was not replaced.

- **Coverage:** labels spread to 866 of 1,140 regions across all 151 photos, with 156
  flagged for review.
- **Accuracy:** on the 9 dishes that appear in at least 2 meal sessions, the WED-only
  head named 51% of regions correctly. The head fine-tuned with Amrita data named 77%
  correctly, when each session is tested with a head trained on the other sessions.
- **Salad inflates this:** salad is 276 of the 651 regions and scores 100%. Without
  salad, the fine-tuned head scores 61%.
- **Weakest dishes:** the orange and brown liquids (tomato soup 13%, kofta curry 21%,
  rajma 31%, sambar 47%), which are mostly confused with each other. Several of these
  are also the least certain draft labels.

## Reproduction

```powershell
python tune_rejection.py                       # development selection
python evaluate_pipeline.py --wed ../datasets/WED --partition test --configs config.yaml --cache-features --out outputs/rejection_test_cache
python tune_rejection.py --cache outputs/rejection_test_cache/test/config --allow-test --out outputs/rejection/test_report.json
python evaluate_pipeline.py --wed ../datasets/WED --partition test --configs config.yaml --out outputs/rejection_test_2026-12-20
python evaluate_weights.py --no-plate-detector --out outputs/weight_eval_wrapper_check
python propagate_amrita_labels.py
python train_amrita_head.py --out outputs/draft_preview/recognition_head_amrita_DRAFT.npz --report outputs/draft_preview/amrita_head_evaluation_DRAFT.json
```

## Next steps

1. Review the 30 `check=yes` rows (and spot-check the rest), then rerun propagation and
   training to replace the preview.
2. Weigh a few Amrita portions (phulka, curd cup, rice, dal) to check the learned weights.
3. Fix kofta and other split regions at the source: merge pieces inside one bowl
   during segmentation, or retrain the weight model with partial-dish crops.
