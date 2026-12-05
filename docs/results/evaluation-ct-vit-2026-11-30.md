# Colour/texture ViT training and integration: 30 November 2026

## Implementation

`ColourTextureViT` now has a training workflow and checkpoint-backed pipeline
mode. Its input combines ImageNet-normalised RGB, four circular HSV features,
and eight fixed Gabor responses (four orientations, two wavelengths). The extra
channels are batch-normalised. A ViT-Small backbone feeds a 41-class head and a
256-dimensional L2-normalised embedding projection.

`train_ct_vit.py` trains classification cross-entropy plus supervised contrastive
loss with weight 0.1 and temperature 0.1. Each crop contributes two independently
flipped views. Both training and inference resize to 224 by 224 and preserve
RGB in [0, 1] until the model computes its colour/texture features.

## Training run

- Source: the existing 3,809-crop WED training manifest, 183 plates, 41 dishes.
- Training: 2,862 crops from 146 plates.
- Validation: 947 crops from 37 disjoint plates; seed 42, validation fraction 0.2.
- Reserved evaluation plates were checked against the crop manifest and excluded.
- ImageNet-pretrained `vit_small_patch16_224`, 20 epochs, AdamW, learning rate
  0.0001, weight decay 0.01, cosine schedule, batch 8 original crops / 16 views.
- CUDA mixed precision on an NVIDIA RTX 3050 Laptop GPU with 6 GB memory.
- Best checkpoint: epoch 16, validation crop accuracy **94.51% (895/947)**,
  validation cross-entropy **0.2652**.
- Artifact: `checkpoints/ct_vit/best.pt` (excluded from Git), with class labels,
  model configuration, weights and split provenance embedded in the checkpoint.

The validation result was used to select the checkpoint; it is not an independent
test estimate. Source split, all epoch metrics, checkpoint hash and development
results are recorded in [the accompanying JSON](evaluation-ct-vit-2026-11-30.json).

## Full-pipeline development comparison

Ran both configurations on the same existing 12 development plates, containing
138 annotated dishes. A correct dish requires the right label and one-to-one
mask IoU of at least 0.5. The evaluator rejected overlap with either the
colour/texture training plates or checkpoint-selection plates before inference.

| Metric | DINOv2 + linear head | Colour/texture ViT |
|---|---:|---:|
| Predictions | 158 | 158 |
| Correctly named and localized dishes | 116 | 114 |
| Precision | 73.42% | 72.15% |
| Recall | 84.06% | 82.61% |
| F1 | 78.38% | 77.03% |
| Localization recall | 89.13% | 89.13% |
| Mean inference seconds per plate | 4.76 | 7.15 |

Timing is from one sequential local run and is not a controlled performance
benchmark. The colour/texture model is trained and operational, but does not
outperform the baseline in this comparison. `config.yaml` therefore retains
DINOv2; `config.ct_vit.yaml` selects the new model explicitly. No final test-set
evaluation was run and no improvement from the added feature channels is claimed.
That claim would require an RGB-only ablation with the same training protocol.

The baseline classifier was trained on all 3,809 crops, whereas the colour/texture
model held out 947 of those crops for checkpoint selection. This compares the
available pipelines, not two methods trained with identical supervision.

## Reproduce

```powershell
python train_ct_vit.py --epochs 20 --batch 8 --out checkpoints/ct_vit
python evaluate_pipeline.py --wed ../datasets/WED --partition dev --configs config.yaml config.ct_vit.yaml --out outputs/ct_comparison_2026-11-30
python run_pipeline.py --image data/samples/thali_01.jpg --config config.ct_vit.yaml --out outputs/ct_vit
python -m pytest tests -q
```

The trainer refuses to overwrite an existing `best.pt`; use a different output
directory and point `classifier.checkpoint` to it when retraining. Twenty-four
tests passed, covering colour values, Gabor responses, training gradients,
checkpoint round trips, empty input, pipeline routing and split/leakage checks.
Weight/nutrition estimation retains its prior limitations.
