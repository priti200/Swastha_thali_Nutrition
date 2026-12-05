# Linear recognition head evaluation: 28 November 2026

## Method

Trained a 41-class linear classifier over the frozen DINOv2-small embeddings in
the diverse prototype bank: **3,809 crops from 183 WED training plates**.
Prototype provenance was checked against the reserved-plate manifest; there was
no overlap. The model was trained for 100 epochs with AdamW (learning rate
0.03, weight decay 0.001). Segmentation masks, prompts, and detector weights
were unchanged.

The head was selected on the 12-plate development partition. The held-out
comparison below was then run once on the same 36-plate / 407-dish WED test
subset used in previous reports. This is a repeat evaluation, not a new
independent holdout.

## Results

| Metric | DINOv2/kNN, k=9 | DINOv2 + linear head |
|---|---:|---:|
| Correctly named and localized dishes | 319 | **335** |
| Predictions | 483 | 483 |
| Precision | 66.0% | **69.4%** |
| Recall | 78.4% | **82.3%** |
| F1 | 71.7% | **75.3%** |
| Localization recall | 88.0% | 88.0% |
| Mean inference seconds / image | 2.49 | 2.45 |

On the 12 development plates, kNN scored 110/138 correct (F1 **74.3%**); the
linear head scored 116/138 (F1 **78.4%**). The unchanged localization score
indicates that the measured gain came from dish labeling, not improved masks.
Timing differences are not considered meaningful.

An additional development-only sweep tested k in {3, 5, 9, 12, 15, 21, 31}
and mask NMS disabled, 0.50, or 0.70. k=9 remained the strongest kNN setting
(F1 74.3%; the next best was k=15 at 73.0%). The linear head was the only tested
candidate to exceed it. NMS variants produced the same scores on this partition.

## Development error analysis

Class counts are small and should be treated as diagnostic, not stable class
benchmarks. The weakest observed classes for the linear head were:

| Dish | Ground-truth count | Correct | False positives | Misses | F1 |
|---|---:|---:|---:|---:|---:|
| kakarakaya-fry | 1 | 0 | 0 | 1 | 0.00 |
| Papaya | 2 | 1 | 4 | 1 | 0.29 |
| veg-pulao | 1 | 1 | 3 | 0 | 0.40 |
| salad | 12 | 8 | 13 | 4 | 0.48 |
| beetroot-kobari | 3 | 1 | 0 | 2 | 0.50 |

Frequent localized label confusions included `tomato-pappu` → `non-spicy-dal`
(2) and `veg-pulao` → `steamed-rice` (2). The salad and fruit false positives
also warrant review. Further tuning on these 12 plates risks overfitting; the
next robust step is collecting more labeled plates or creating a new untouched
evaluation set before class-specific changes.

## Reproduction

```powershell
python make_crops_from_masks.py --wed ../datasets/WED --split train --out data/ds_crops_round2 --per-class 100 --diverse --exclude-plates docs/results/round2-fresh-plates.json
python build_prototypes.py --src data/ds_crops_round2 --out data/prototypes_round2.npz --config config.round1.yaml
python train_recognition_head.py --prototypes data/prototypes_round2.npz --exclude-plates docs/results/round2-fresh-plates.json --out data/recognition_head_round2.npz
python evaluate_pipeline.py --wed ../datasets/WED --partition dev --configs config.round2.yaml config.yaml --out outputs/linear_dev
python evaluate_pipeline.py --wed ../datasets/WED --partition test --configs config.round2.yaml config.yaml --out outputs/linear_test
```

The final test command should only be used for a frozen comparison; use the
development partition for selection. The linear parameters are stored in
`data/recognition_head_round2.npz`.
