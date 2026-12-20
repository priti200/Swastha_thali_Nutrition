"""Evaluate one view per WED plate, with fixed disjoint development/test plates.

Each ground-truth dish is one semantic class region (WED's annotation unit).
Report label-aware mask IoU>=0.5 precision/recall/F1, plus localization alone.
Prototypes must be built from WED train only. Tune on dev, then run test once.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from thali.pipeline import ThaliPipeline, draw_result
from thali.matching import LinearEmbeddingClassifier, PrototypeKNN
from thali.thali_data import WED


def match_count(ious, allowed, threshold):
    valid = (ious >= threshold) & allowed
    if not valid.size:
        return 0
    # Cardinality takes precedence over IoU when assigning one-to-one matches.
    rows, cols = linear_sum_assignment(valid.astype(float) * (min(valid.shape) + 1) +
                                       np.where(valid, ious, 0), maximize=True)
    return int(valid[rows, cols].sum())


def score_image(result, mask, names, threshold=0.5):
    ids, counts = np.unique(mask, return_counts=True)
    ids = [int(i) for i, n in zip(ids, counts) if i != 0 and n >= 800]
    segments, items = result['segments'], result['items']
    ious = np.zeros((len(segments), len(ids)))
    same = np.zeros_like(ious, dtype=bool)
    for j, cid in enumerate(ids):
        gt = mask == cid
        for i, (seg, item) in enumerate(zip(segments, items)):
            intersection = np.count_nonzero(seg.mask & gt)
            union = np.count_nonzero(seg.mask | gt)
            ious[i, j] = intersection / max(union, 1)
            same[i, j] = item['dish'].casefold() == names[cid].casefold()
    # An "unknown" region is an abstention, not a dish claim: it is neither a prediction
    # nor a false positive, but the ground-truth dish it covers still counts as missed.
    # Localization is still scored on every segment.
    return dict(predicted=sum(item['dish'] != 'unknown' for item in items), actual=len(ids),
                correct=match_count(ious, same, threshold),
                localized=match_count(ious, np.ones_like(same), threshold))


def metrics(counts):
    p = counts['correct'] / max(counts['predicted'], 1)
    r = counts['correct'] / max(counts['actual'], 1)
    return {**counts, 'precision': p, 'recall': r, 'f1': 2*p*r/max(p+r, 1e-12),
            'localization_recall': counts['localized']/max(counts['actual'], 1)}


def recognition_provenance(cfg, root, selected, require_source=False):
    """Reject evaluation leakage from either training or model-selection plates."""
    c = cfg['classifier']
    if c.get('mode') == 'ct_vit':
        import torch
        path = root / c['checkpoint']
        payload = torch.load(path, map_location='cpu', weights_only=True)
        source = payload['provenance']
        used = set(source['train_plate_ids']) | set(source['val_plate_ids'])
        if used.intersection(selected):
            raise ValueError('Evaluation plates contributed colour/texture training or validation crops')
        return {'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'training_plate_ids': source['train_plate_ids'],
                'validation_plate_ids': source['val_plate_ids']}
    path = root / c['prototypes']
    if not path.is_file():
        raise ValueError('Build training-only prototypes before evaluating')
    source_path = path.with_suffix('.manifest.json')
    source = json.loads(source_path.read_text()) if source_path.is_file() else None
    if require_source and source is None:
        raise ValueError('Reserved-plate evaluation requires a prototype provenance manifest')
    if source and set(source['plate_ids']).intersection(selected):
        raise ValueError('Evaluation plates contributed prototype crops')
    return {'prototype_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'prototype_source': 'WED train (must be built separately)',
            'prototype_plate_ids': source['plate_ids'] if source else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wed', default='data/datasets/WED')
    ap.add_argument('--configs', nargs='+', default=['config.baseline.yaml', 'config.yaml'])
    ap.add_argument('--partition', choices=['dev', 'test'], default='dev')
    ap.add_argument('--out', default='outputs/evaluation')
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--cache-features', action='store_true', help='save embeddings and detector scores for development experiments')
    ap.add_argument('--split', choices=['train', 'test'], default='test')
    ap.add_argument('--plates', help='explicit JSON list of reserved plate IDs (requires prototype provenance)')
    args = ap.parse_args()
    ds = WED(args.wed)
    samples = ds.samples(args.split)
    by_plate = {}
    for sample in samples:
        by_plate.setdefault(sample.plate_id, sample)
    plates = sorted(by_plate)
    random.Random(42).shuffle(plates)
    n_dev = max(1, len(plates)//4)
    selected = plates[:n_dev] if args.partition == 'dev' else plates[n_dev:]
    if args.plates:
        selected = json.loads(Path(args.plates).read_text())
        if len(selected) != len(set(selected)) or any(p not in by_plate for p in selected):
            raise ValueError('Reserved plate list contains duplicates or unknown IDs')
    training_ids = {s.plate_id for s in ds.samples('train')}
    if not args.plates:
        assert not training_ids.intersection(selected), 'Use an explicit reserved plate list when evaluating the train directory'
    if not selected:
        raise ValueError('No evaluation plates')
    out = Path(args.out) / args.partition
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'dev': plates[:n_dev], 'test': plates[n_dev:], 'seed': 42,
                'ground_truth_min_pixels': 800, 'mask_iou_threshold': args.iou}
    if args.plates:
        manifest = {'reserved': selected, 'dataset_directory': args.split,
                    'ground_truth_min_pixels': 800, 'mask_iou_threshold': args.iou}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    pipe = None
    summaries = {}
    for config in args.configs:
        from thali.pipeline import load_config
        cfg, root = load_config(config)
        provenance = recognition_provenance(cfg, root, selected, require_source=bool(args.plates))
        # Release the old models before switching encoder families/checkpoints.
        if pipe is not None and (cfg['classifier'].get('mode') == 'ct_vit'
                                 or previous_cfg['classifier'].get('mode') == 'ct_vit'):
            del pipe
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            pipe = None
        if pipe is None:
            pipe = ThaliPipeline(cfg, root)
        else:
            # Share neural weights while allowing separately selected prototype banks.
            if cfg['classifier']['encoder'] != previous_cfg['classifier']['encoder']:
                raise ValueError('Use the same encoder when sharing model instances')
            for key in ('grounding_dino', 'sam2'):
                if cfg['segmentation'][key] != previous_cfg['segmentation'][key]:
                    raise ValueError('Model weights must match between configurations')
            pipe.segmenter.cfg = cfg['segmentation']
            c = cfg['classifier']
            pipe.classifier_mode = c.get('mode', 'knn')
            if c.get('mode', 'knn') == 'linear':
                pipe.knn = None
                pipe.linear_classifier = LinearEmbeddingClassifier.load(root / c['head'], c.get('min_confidence', 0.0))
            else:
                pipe.knn = PrototypeKNN.load(root / c['prototypes'], k=c['k'], min_similarity=c['min_similarity'])
                pipe.linear_classifier = None
        previous_cfg = cfg
        name = Path(config).stem
        target = out / name
        target.mkdir(exist_ok=True)
        (target / 'config.json').write_text(json.dumps(cfg, indent=2))
        (target / 'provenance.json').write_text(json.dumps({
            **provenance,
            'configuration': Path(config).as_posix(),
        }, indent=2))
        totals = dict(predicted=0, actual=0, correct=0, localized=0)
        records = []
        for index, plate in enumerate(selected, 1):
            sample = by_plate[plate]
            image = sample.image()
            started = time.perf_counter()
            result = pipe.run(image)
            inference_seconds = time.perf_counter() - started
            counts = score_image(result, sample.mask(), ds.index_map, args.iou)
            for key in totals:
                totals[key] += counts[key]
            record = {'plate_id': plate, 'stamp': sample.stamp, **counts,
                      'inference_seconds': inference_seconds, 'items': result['items']}
            records.append(record)
            masks = (np.stack([s.mask for s in result['segments']]) if result['segments'] else
                     np.empty((0, image.height, image.width), dtype=bool))
            cached = {'masks': masks}
            if args.cache_features:
                cached.update(embeddings=result['embeddings'],
                              boxes=np.array([s.box for s in result['segments']]).reshape(-1, 4),
                              scores=np.array([s.score for s in result['segments']]),
                              det_labels=np.array([s.det_label for s in result['segments']]))
            np.savez_compressed(target / f'{sample.stamp}_masks.npz', **cached)
            draw_result(image, result).save(target / f'{sample.stamp}.jpg')
            (target / 'predictions.json').write_text(json.dumps(records, indent=2))
            print(f'{name} {index}/{len(selected)} {plate}: {counts}', flush=True)
        summaries[name] = metrics(totals)
        summaries[name]['mean_inference_seconds'] = sum(r['inference_seconds'] for r in records)/len(records)
        (out / 'summary.json').write_text(json.dumps(summaries, indent=2))
        print(name, json.dumps(summaries[name]), flush=True)


if __name__ == '__main__':
    main()
