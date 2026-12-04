"""Compare models across seeds on the same images, with a paired image bootstrap."""
import argparse
import json
from pathlib import Path
import numpy as np

CLASSES = ['lying', 'sitting', 'standing', 'other']


def f1_per_class(target, predicted):
    matrix = np.bincount(4*target+predicted, minlength=16).reshape(4, 4)
    diagonal = np.diag(matrix)
    precision, recall = diagonal/np.maximum(matrix.sum(0), 1), diagonal/np.maximum(matrix.sum(1), 1)
    return 2*precision*recall/np.maximum(precision+recall, 1e-12)


def load(folders, split):
    data = [np.load(folder/f'{split}.npz') for folder in folders]
    targets = {d['target'].tobytes() for d in data}
    if len(targets) != 1:
        raise ValueError('Runs were not evaluated on the same samples')
    return data[0]['target'], np.stack([d['probabilities'].argmax(1) for d in data])


def summary(target, predicted):
    f1 = np.stack([f1_per_class(target, row) for row in predicted])
    accuracy = (predicted == target).mean(axis=1)
    return {'seeds': len(predicted), 'macro_f1_each_seed': f1.mean(axis=1).tolist(),
            'macro_f1_mean': float(f1.mean(axis=1).mean()), 'macro_f1_sd': float(f1.mean(axis=1).std(ddof=1)),
            'accuracy_mean': float(accuracy.mean()), 'accuracy_sd': float(accuracy.std(ddof=1)),
            'per_class_f1_mean': dict(zip(CLASSES, f1.mean(axis=0).tolist())),
            'per_class_f1_sd': dict(zip(CLASSES, f1.std(axis=0, ddof=1).tolist()))}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--split', choices=['val', 'test'], required=True)
    p.add_argument('--heads', type=Path, nargs='+', required=True); p.add_argument('--crops', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--resamples', type=int, default=2000)
    a = p.parse_args()
    target, heads = load(a.heads, a.split)
    crop_target, crops = load(a.crops, a.split)
    if not np.array_equal(target, crop_target):
        raise ValueError('Head and crop runs were not evaluated on the same samples')
    rng = np.random.default_rng(2026)
    differences = []
    for _ in range(a.resamples):
        index = rng.integers(0, len(target), len(target))
        head_f1 = np.mean([f1_per_class(target[index], row[index]).mean() for row in heads])
        crop_f1 = np.mean([f1_per_class(target[index], row[index]).mean() for row in crops])
        differences.append(head_f1-crop_f1)
    head, crop = summary(target, heads), summary(target, crops)
    report = {'split': a.split, 'boxes': 'annotated', 'head': {'runs': [f.name for f in a.heads], **head},
              'crop': {'runs': [f.name for f in a.crops], **crop},
              'head_minus_crop_macro_f1': head['macro_f1_mean']-crop['macro_f1_mean'],
              'head_minus_crop_95_interval': np.quantile(differences, [.025, .975]).tolist(),
              'bootstrap_unit': 'source image, paired across models with seeds held fixed; does not establish subject independence or cover training randomness'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
