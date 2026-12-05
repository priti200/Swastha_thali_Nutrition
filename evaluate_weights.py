"""Measure weight and weight-driven calorie error on WED with ground-truth masks.

Ground-truth dish masks and labels are used ("oracle" masks), so the result isolates
the weight estimator from detection/recognition errors. Compared estimators:

  geometric   current pipeline placeholder (area x depth x density, plate box as scale)
  calibrated  per-dish grams per cm^2, fitted (median) on WED train plates only
  learned     ResNet18 checkpoint from train_weight_estimator.py (if --checkpoint exists)

Calories use the same dish-table kcal/100 g for prediction and ground truth, so the
calorie error reflects weight error only, not nutrition-table error.

Example:
    python evaluate_weights.py --wed ../datasets/WED --out outputs/weight_eval
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from thali.estimation import GeometricWeightEstimator, WeightEstimationNetwork
from thali.nutrition import DishTable
from thali.pipeline import load_config, resolve_device
from thali.segmentation import GroundedSAM2, Segment
from thali.thali_data import WED

MIN_PIXELS = 800  # same ground-truth size threshold as evaluate_pipeline.py


class PlateDetector:
    """GroundingDINO only: SAM2 is not needed to find the plate box."""
    detect = GroundedSAM2.detect
    plate_box = GroundedSAM2.plate_box

    def __init__(self, cfg, device):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.cfg, self.device = cfg, device
        self.processor = AutoProcessor.from_pretrained(cfg["grounding_dino"])
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(cfg["grounding_dino"]).to(device).eval()


def plate_boxes(samples, detector, cache_path):
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    for index, sample in enumerate(samples, 1):
        if sample.stamp not in cache:
            box = detector.plate_box(sample.image())
            cache[sample.stamp] = None if box is None else [float(v) for v in box]
            if index % 50 == 0:
                print(f"plate boxes {index}/{len(samples)}", flush=True)
                cache_path.write_text(json.dumps(cache))
    cache_path.write_text(json.dumps(cache))
    return cache


def dish_regions(sample, names):
    mask = sample.mask()
    for class_id, grams in sample.weights.items():
        region = mask == class_id
        if region.sum() >= MIN_PIXELS:
            yield names[class_id], region, grams


def fit_calibration(samples, names, boxes, geometric):
    """Median grams per cm^2 for each dish, plus a global fallback."""
    ratios = {}
    for sample in samples:
        scale = geometric.px_per_cm(boxes[sample.stamp])
        for dish, region, grams in dish_regions(sample, names):
            ratios.setdefault(dish, []).append(grams / (region.sum() / scale ** 2))
    everything = [r for values in ratios.values() for r in values]
    return {d: statistics.median(v) for d, v in ratios.items()}, statistics.median(everything)


def load_learned(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = WeightEstimationNetwork(payload["backbone"], pretrained=False, max_grams=payload["max_grams"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload


def summarize(rows, unit="g"):
    errors = np.array([r["pred"] - r["true"] for r in rows])
    true = np.array([r["true"] for r in rows])
    ape = np.abs(errors) / np.maximum(true, 1.0)
    return {"n": len(rows), f"mae_{unit}": float(np.abs(errors).mean()),
            f"rmse_{unit}": float(np.sqrt((errors ** 2).mean())), f"bias_{unit}": float(errors.mean()),
            "median_ape": float(np.median(ape)), "mape": float(ape.mean()),
            "within_20pct": float((ape <= 0.2).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wed", default="../datasets/WED")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/weight_resnet18/best.pt")
    ap.add_argument("--all-views", action="store_true", help="score every view, not one per plate")
    ap.add_argument("--no-plate-detector", action="store_true",
                    help="skip GroundingDINO; every image uses the fallback px/cm scale")
    ap.add_argument("--out", default="outputs/weight_eval")
    args = ap.parse_args()

    cfg, root = load_config(args.config)
    device = resolve_device(cfg["device"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wed = WED(args.wed)
    names = wed.index_map
    table = DishTable(root / cfg["dish_table"])
    geometric = GeometricWeightEstimator(table, **cfg["weight"])

    train = wed.samples("train")
    test = wed.samples("test")
    if not args.all_views:
        first = {}
        for sample in test:
            first.setdefault(sample.plate_id, sample)
        test = list(first.values())
    assert not {s.plate_id for s in train} & {s.plate_id for s in test}, "train/test plates overlap"

    if args.no_plate_detector:
        boxes = {s.stamp: None for s in train + test}
    else:
        detector = PlateDetector(cfg["segmentation"], device)
        boxes = plate_boxes(train + test, detector, out / "plate_boxes.json")
        del detector
        torch.cuda.empty_cache()
    missing = sum(boxes[s.stamp] is None for s in test)

    calibration, global_ratio = fit_calibration(train, names, boxes, geometric)

    learned = None
    if Path(args.checkpoint).is_file():
        model, payload = load_learned(args.checkpoint, device)
        assert not set(payload["train_plates"]) & {s.plate_id for s in test}
        transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        learned = (model, transform)

    methods = ["geometric", "calibrated"] + (["learned"] if learned else [])
    rows = {m: [] for m in methods}
    plates = []
    for sample in test:
        image = sample.image()
        box = boxes[sample.stamp]
        scale = geometric.px_per_cm(box)
        plate = {"plate_id": sample.plate_id, "stamp": sample.stamp, "plate_box_found": box is not None,
                 **{f"{m}_{k}": 0.0 for m in methods for k in ("pred_g", "pred_kcal")},
                 "true_g": 0.0, "true_kcal": 0.0, "kcal_known": True}
        for dish, region, grams in dish_regions(sample, names):
            ys, xs = np.where(region)
            bbox = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)
            preds = {
                "geometric": geometric(image, Segment(bbox, region, 1.0, dish), dish, box),
                "calibrated": calibration.get(dish, global_ratio) * region.sum() / scale ** 2,
            }
            if learned:
                model, transform = learned
                crop = transform(image.crop(tuple(int(v) for v in bbox))).unsqueeze(0).to(device)
                area = torch.tensor([region.sum() / region.size], dtype=torch.float32, device=device)
                with torch.inference_mode():
                    preds["learned"] = float(model(crop, area)[0])
            kcal100 = (table.get(dish) or {}).get("kcal_per_100g")
            plate["true_g"] += grams
            if kcal100 is None:
                plate["kcal_known"] = False
            else:
                plate["true_kcal"] += grams * kcal100 / 100
            for m, pred in preds.items():
                rows[m].append({"plate_id": sample.plate_id, "dish": dish, "true": grams, "pred": float(pred)})
                plate[f"{m}_pred_g"] += pred
                if kcal100 is not None:
                    plate[f"{m}_pred_kcal"] += pred * kcal100 / 100
        plates.append(plate)

    report = {"plates": len(test), "views": "all" if args.all_views else "one per plate",
              "test_views_without_plate_box": missing,
              "plate_detector": not args.no_plate_detector, "masks": "ground truth (oracle)",
              "calibration_fitted_on": f"WED train, {len({s.plate_id for s in train})} plates",
              "dish": {m: summarize(rows[m]) for m in methods}, "plate": {}, "per_dish_mae_g": {}}
    for m in methods:
        g = [{"true": p["true_g"], "pred": p[f"{m}_pred_g"]} for p in plates]
        k = [{"true": p["true_kcal"], "pred": p[f"{m}_pred_kcal"]} for p in plates if p["kcal_known"]]
        report["plate"][m] = {"grams": summarize(g), "kcal": summarize(k, "kcal")}
    for dish in sorted({r["dish"] for r in rows["geometric"]}):
        report["per_dish_mae_g"][dish] = {
            "n": sum(r["dish"] == dish for r in rows["geometric"]),
            **{m: round(float(np.mean([abs(r["pred"] - r["true"]) for r in rows[m] if r["dish"] == dish])), 1)
               for m in methods}}

    (out / "summary.json").write_text(json.dumps(report, indent=2))
    (out / "dish_predictions.json").write_text(json.dumps(rows, indent=2))
    (out / "plate_predictions.json").write_text(json.dumps(plates, indent=2))
    print(f"{len(test)} plates, {len(rows['geometric'])} dishes, {missing} without plate box")
    for m in methods:
        d, p = report["dish"][m], report["plate"][m]
        print(f"{m:>10}: dish MAE {d['mae_g']:.1f} g | median APE {d['median_ape']:.0%} | "
              f"within 20% {d['within_20pct']:.0%} | plate kcal MAE {p['kcal']['mae_kcal']:.0f} kcal "
              f"(median APE {p['kcal']['median_ape']:.0%})")


if __name__ == "__main__":
    main()
