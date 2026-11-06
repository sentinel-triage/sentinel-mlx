"""Held-out evaluation with bbox-heuristic baseline and confidence coverage."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from model import PostureNet, classification_metrics, aspect_prediction
from train import Crops


def build_report(rows, probabilities, split, checkpoint):
    target = np.array([r['class_id'] for r in rows]); predicted = probabilities.argmax(1)
    confidence = probabilities.max(1)
    heuristic = np.array([aspect_prediction(r['box'][2]-r['box'][0], r['box'][3]-r['box'][1]) for r in rows])
    metrics = classification_metrics(target, predicted)
    ece = 0.0
    for low in np.arange(0, 1, .1):
        mask = (confidence >= low) & (confidence < low+.1 if low < .9 else confidence <= 1)
        if mask.any(): ece += mask.mean()*abs((predicted[mask] == target[mask]).mean()-confidence[mask].mean())
    metrics['ece_10_bins'] = float(ece)
    coverage = {}
    for threshold in [.5, .6, .7, .8, .9]:
        mask = confidence >= threshold
        coverage[str(threshold)] = {'coverage': float(mask.mean()), 'accepted': int(mask.sum()),
                                    'metrics': classification_metrics(target[mask], predicted[mask])}
    # Fixed-seed bootstrap by source image, not by individual person crop.
    rng = np.random.default_rng(2026)
    groups = sorted({r['source_image'] for r in rows})
    indices = {g: [i for i,r in enumerate(rows) if r['source_image'] == g] for g in groups}
    boot = []
    for _ in range(1000):
        selection = np.concatenate([indices[g] for g in rng.choice(groups, size=len(groups), replace=True)])
        boot.append(classification_metrics(target[selection], predicted[selection])['macro_f1'])
    known = target < 3
    comparable = {}
    for name, predictions in [('model', predicted), ('aspect_ratio', heuristic)]:
        subset = classification_metrics(target[known], predictions[known])
        subset['macro_f1_three_target_classes'] = float(np.mean([subset['per_class'][c]['f1'] for c in ['lying', 'sitting', 'standing']]))
        comparable[name] = subset
    return {'three_target_classes_comparison': comparable, 'split': split, 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'model': metrics, 'macro_f1_bootstrap_95_interval': np.quantile(boot, [.025, .975]).tolist(),
            'bootstrap_unit': 'source image; does not establish subject independence',
            'aspect_ratio_baseline': classification_metrics(target, heuristic),
            'fixed_confidence_thresholds_descriptive_only': coverage,
            'note': 'Ground-truth person crops, source action labels; not end-to-end detection or disaster validation.'}


def write_report(report, probabilities, target, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    np.savez_compressed(out.with_suffix('.npz'), probabilities=probabilities, target=target)
    print(json.dumps({'split': report['split'], 'model': report['model'], 'baseline': report['aspect_ratio_baseline']}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    torch.set_num_threads(4)
    rows = [r for r in json.loads((a.data/'manifest.json').read_text())['samples'] if r['split'] == a.split]
    model = PostureNet()
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    model.eval().to(a.device)
    probabilities = []
    with torch.inference_mode():
        for images, labels in DataLoader(Crops(a.data, rows), batch_size=64, shuffle=False):
            probabilities.append(model(images.to(a.device)).softmax(1).cpu().numpy())
    probabilities = np.concatenate(probabilities)
    report = build_report(rows, probabilities, a.split, a.checkpoint)
    write_report(report, probabilities, np.array([r['class_id'] for r in rows]), a.out)


if __name__ == '__main__': main()
