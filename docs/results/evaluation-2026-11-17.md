# Pipeline evaluation: 17 November 2026

## Method

Built 1,025 DINOv2 prototypes (25 crops for each of 41 dishes) exclusively from
WED training images. WED train and test plate IDs have no overlap.

Selected the first timestamped view of each of the 48 WED test plates. Shuffled
plate IDs with Python seed 42: the first 12 plates are the development subset,
and the other 36 are the held-out evaluation subset. All configurations use the
same images, prototypes, DINOv2 encoder, GroundingDINO-tiny and SAM2-small weights.
The selected configuration was frozen before evaluating the 36-plate subset.

A correct prediction requires both the correct dish name (case insensitive) and
mask IoU >= 0.50 with a ground-truth dish. Matches are one-to-one and maximize
the number of valid matches. Each non-background semantic class region with at
least 800 pixels is one annotated dish, including disconnected regions of that
class. Tiny annotations are excluded; predictions on them still count against
precision. Recall therefore measures correctly named **and** localized dishes.
Localization recall ignores dish names but retains the same mask criterion.
Metrics are micro-averaged over plates.

This protocol differs from the earlier six-image report. The old 86% precision
and 17% recall should not be compared directly with these measurements.

## Development experiments (12 plates, 138 annotated dishes)

| Configuration | Correct / predictions | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Original dish-name prompt, threshold 0.30 | 19 / 34 | 55.9% | 13.8% | 22.1% |
| Generic prompt + plate containment, threshold 0.25 | 7 / 9 | 77.8% | 5.1% | 9.5% |
| Separate prompts, threshold 0.15 | 107 / 253 | 42.3% | 77.5% | 54.7% |
| Separate prompts, threshold 0.20 | 106 / 204 | 52.0% | 76.8% | 62.0% |
| **Separate prompts, threshold 0.25 (selected)** | **100 / 165** | **60.6%** | **72.5%** | **66.0%** |

The first revision was rejected. WED contains food in side bowls outside the
main plate, so strict containment can reject valid dishes. Generic food prompts
also tend to return large regions rather than individual dishes on these images.

The selected configuration runs three separate localization prompts:
`bowl .`, `rice . bread . fruit . vegetables .`, and `food .`.
It combines candidate boxes using class-agnostic NMS at IoU 0.50, removes boxes
larger than 60% of the detected plate area, obtains SAM2 masks, and assigns dish
names with the same training-only DINOv2/kNN prototypes. Side bowls are allowed.

## Held-out results (36 plates, 407 annotated dishes)

| Metric | Original | Selected configuration |
|---|---:|---:|
| Predictions | 100 | 477 |
| Correctly named and segmented dishes | 54 | 265 |
| Precision | 54.0% | 55.6% |
| Recall | 13.3% | 65.1% |
| F1 | 21.3% | 60.0% |
| Localization recall (ignoring dish names) | 16.0% | 86.2% |
| Mean inference seconds / image | 1.20 | 2.45 |

Recall improved by **51.8 percentage points**, and F1 by **38.7 percentage points**.
The precision gain is small (1.6 points); no statistical significance claim is
made. Remaining errors include missed regions, extra detections, and confusion
between similar dishes. The extra detector passes approximately double inference
time on this machine.

The evaluation ran on an NVIDIA GeForce RTX 4050 Laptop GPU using PyTorch
2.6.0+cu124, torchvision 0.21.0+cu124, and transformers 5.17.0. Timings cover
pipeline inference (including CPU/GPU transfers), excluding model loading,
ground-truth scoring and output saving.

This report describes the first improvement round, retained as `config.precise.yaml`.
For the subsequent recognition experiment, see
[round two](evaluation-round2-2026-11-17.md). The original is
preserved as `config.baseline.yaml`. In the saved evaluation JSON, `config`
denotes the original baseline (the default at evaluation time), and
`config.precise` denotes the selected configuration. See
[saved measurements](evaluation-2026-11-17.json) for per-plate counts and the
complete split manifest. No parameters were tuned on the final 36-plate subset.

## Reproduction and artifacts

Use the project virtual environment. Set `HF_HOME` to `.cache/huggingface` to reuse
the downloaded weights. The baseline is preserved in `config.baseline.yaml` and
the selected development candidate in `config.precise.yaml`.

```powershell
$env:HF_HOME="$PWD/.cache/huggingface"
./.venv/Scripts/python.exe make_crops_from_masks.py --wed data/datasets/WED --split train --out data/ds_crops --per-class 25
./.venv/Scripts/python.exe build_prototypes.py --src data/ds_crops --config config.baseline.yaml --out data/prototypes.npz
./.venv/Scripts/python.exe evaluate_pipeline.py --partition test --configs config.baseline.yaml config.precise.yaml --out outputs/final_evaluation
./.venv/Scripts/python.exe -m pytest tests/test_evaluation.py -q
```

Raw predictions, annotated images, compressed predicted masks, config snapshots,
prototype hashes, split manifests, and inference times for the final run are in
`outputs/final_evaluation/test/`. Development run summaries are in
`outputs/evaluation/dev/`, `outputs/multiprompt/dev/`, and
`outputs/threshold_comparison/dev/`. Generated artifacts are ignored by Git.

## Limits

This is a 36-image held-out subset, one view per plate, rather than the full WED
benchmark or an evaluation of Amrita mess images. It evaluates the existing
pretrained pipeline, not the proposed colour/texture ViT. Geometric weights and
nutrition estimates remain unvalidated. The nutrition table does not cover all
41 WED labels, so many predictions have no calorie value. No improvement in
weight or calorie error is claimed.

The separate SegFormer training correction includes the last partial batch and
gradient accumulation group in future runs. SegFormer was not trained or used
for the detection experiments reported here.
