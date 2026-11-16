# Recognition improvement experiment: 17 November 2026

## Changes and selection

The previous improved default used 1,025 crops from 52 WED training plates,
with five-neighbour voting. Sorted crop selection repeatedly sampled nearby
views of the same plates, limiting reference diversity.

The new candidate uses **3,809 crops from 183 plates**, visiting each shuffled
plate before adding a second view. Each dish contributes at most 100 crops;
all 41 classes are represented. Crop generation uses seed 42 and blacked-out
mask backgrounds, as before. DINOv2-small and all detector/SAM2 weights remain
unchanged. Encoding now streams images in batches instead of retaining all
crop images in memory.

Selection used only the existing 12 development plates (138 annotated dishes).
Compared two prototype banks, k in {1, 3, 5, 9}, and mask NMS disabled or set to
0.50/0.70: 24 configurations in total. The selected setting maximizes development
micro-F1: **nine neighbours, the diverse prototype bank, and mask NMS at 0.50**.

| Development metric | Previous default | Selected candidate |
|---|---:|---:|
| Correct dishes | 100 | 110 |
| Predictions | 165 | 164 |
| Precision | 60.6% | 67.1% |
| Recall | 72.5% | 79.7% |
| F1 | 66.0% | 72.8% |

Mask NMS alone removed just one extra development prediction. The principal gain
comes from recognition with the more varied reference bank and changed voting.

## Fresh evaluation design

The earlier 36-plate test set has already been reported. To obtain an additional
fresh check, selected 36 plate IDs from the WED **train directory** that contributed
no crops to the previous prototype bank. The pool contained 167 such plates;
shuffled it with seed 20261117 and reserved the first 36 before fitting the new
prototype bank. Every view of each reserved plate was excluded from the new
reference bank. Selected one timestamped view per plate for evaluation.

These are newly reserved evaluation plates, **not the official WED test split**.
Both configurations are evaluated on exactly the same reserved images. Source
plate manifests are checked for both banks, and evaluation fails on any overlap.
The reserved IDs are in [round2-fresh-plates.json](round2-fresh-plates.json).

Scoring is unchanged: correct dish name plus mask IoU >= 0.50, one-to-one matches,
background excluded, ground-truth semantic regions >= 800 pixels. Predictions
on smaller regions still count against precision. No fresh evaluation labels
were used to select prototype/voting/mask settings.

## Fresh evaluation results (36 plates, 401 dishes)

| Metric | Previous default | New candidate |
|---|---:|---:|
| Correct dishes | 275 | 310 |
| Predictions | 466 | 464 |
| Precision | 59.0% | 66.8% |
| Recall | 68.6% | 77.3% |
| F1 | 63.4% | 71.7% |
| Localization recall | 88.3% | 88.3% |
| Mean inference seconds/image | 2.49 | 2.57 |

The unchanged localization recall and 35 additional correct dishes support a
recognition improvement. Precision increased 7.8 percentage points, recall 8.7,
and F1 8.2. The comparison was run after freezing the development selection.
No statistical significance claim is made for this small subset.

## Earlier 36-plate set: direct comparison (407 dishes)

After the fresh check, ran the frozen candidate on the earlier 36-plate WED test
subset. This set was previously reported and is therefore a **repeat evaluation**,
not another untouched holdout. It was not used to select the round-two settings.

| Metric | Previous default | New default |
|---|---:|---:|
| Correct dishes | 265 | 314 |
| Predictions | 477 | 475 |
| Precision | 55.6% | 66.1% |
| Recall | 65.1% | 77.1% |
| F1 | 60.0% | 71.2% |
| Localization recall | 86.2% | 86.2% |

The new configuration is now `config.yaml`, also retained as `config.round2.yaml`.
The previous default is preserved as `config.round1.yaml`. Detailed measurements,
per-plate counts, prototype source plate IDs and hashes, and the full development
search are in [evaluation-round2-2026-11-17.json](evaluation-round2-2026-11-17.json).
Eleven tests pass, covering evaluation matching, duplicate masks, diverse sampling,
and rejection of undocumented prototype crops.

Inference on the fresh paired comparison averaged 2.49 vs 2.57 seconds/image on
the RTX 4050 Laptop GPU. In the separate earlier-set rerun, the new configuration
averaged 2.21 seconds/image. These timings vary between runs; no inference-speed
improvement is claimed.

## Reproduction

```powershell
$env:HF_HOME="$PWD/.cache/huggingface"
./.venv/Scripts/python.exe make_crops_from_masks.py --wed data/datasets/WED --split train --out data/ds_crops_round2 --per-class 100 --diverse --exclude-plates docs/results/round2-fresh-plates.json
./.venv/Scripts/python.exe build_prototypes.py --src data/ds_crops_round2 --out data/prototypes_round2.npz --config config.round1.yaml
./.venv/Scripts/python.exe evaluate_pipeline.py --partition test --split train --plates docs/results/round2-fresh-plates.json --configs config.round1.yaml config.round2.yaml --out outputs/round2_fresh
```

Original prototypes (`data/prototypes.npz`) and their source manifest must also
exist for the comparison. Regenerate them from 25 sequential training crops per
class using the original configuration and `--out data/prototypes.npz`.

For development selection, cache `config.round1.yaml` on the development partition
with `evaluate_pipeline.py --cache-features`, then pass its cache directory to
`tune_recognition.py --cache`. The tuner accepts only the complete development
partition, and never a test cache. Masks/features are reused so classifier
selection does not change detector outputs.

## Limitations

The fresh evaluation and earlier test set cover public WED images, not Amrita
mess images. The small development partition limits tuning confidence. No claim
is made about unmeasured weight/calorie error, the proposed colour/texture ViT,
or a trained SegFormer. Nutrition lookup still lacks entries for many WED dish
names. Similar-looking dishes and extra detections remain sources of error.
