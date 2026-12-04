"""Out-of-fold soft targets from the four-class keypoint MLP for the head's training people."""
import argparse
import json
from pathlib import Path
import sys
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'training'/'keypoints')]
from fit_keypoints import CV_SEED, FOUR, MLP_SEEDS, full, lookup
from pose_features import class_scores, features, fit_mlp, matched_rows

CLASS_COUNT, THRESHOLD, FOLDS = 4, .25, 5


def teacher_probabilities(x_train, y_train, x_test, seeds=MLP_SEEDS):
    """Mean class probabilities of MLPs fitted with each seed, columns in class order 0 to 3."""
    output = []
    for seed in seeds:
        model = fit_mlp(x_train, y_train, seed)
        if list(model.classes_) != list(range(CLASS_COUNT)):
            raise ValueError(f'The teacher saw classes {list(model.classes_)}')
        output.append(model.predict_proba(x_test))
    return np.mean(output, axis=0)


def out_of_fold(x, y, predict=teacher_probabilities):
    """Each person is predicted by models fitted on the other folds only."""
    result = np.zeros((len(y), CLASS_COUNT))
    for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=CV_SEED).split(x, y):
        result[test] = predict(x[train], y[train], x[test])
    return result


def split_people(samples, cache, split):
    rows = [r for r in samples if r['split'] == split]
    found, chosen = matched_rows([r['box'] for r in rows], [cache[r['source_image']] for r in rows], THRESHOLD)
    return np.array([r['class_id'] for r in rows]), found, chosen


def main():
    p = argparse.ArgumentParser(); p.add_argument('--pose-cache', type=Path, required=True); p.add_argument('--polar-data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    warnings.simplefilter('error', ConvergenceWarning)
    samples = json.loads((a.polar_data/'manifest.json').read_text())['samples']
    cache = lookup(np.load(a.pose_cache))
    target, found, chosen = split_people(samples, cache, 'train')
    x, y = features(chosen[found]), target[found]
    soft = np.zeros((len(target), CLASS_COUNT), dtype=np.float32)
    soft[found] = out_of_fold(x, y)
    val_target, val_found, val_chosen = split_people(samples, cache, 'val')
    val_soft = teacher_probabilities(x, y, features(val_chosen[val_found]))
    names = list(FOUR)
    report = {'threshold': THRESHOLD, 'folds': FOLDS, 'fold_seed': CV_SEED, 'mlp_seeds': MLP_SEEDS,
              'train': {'people': len(target), 'with_target': int(found.sum()),
                        'with_target_per_class': {n: int(found[target == c].sum()) for n, c in FOUR.items()},
                        'out_of_fold_found_only': class_scores(y, soft[found].argmax(1), FOUR),
                        'mean_probability_of_true_class': float(soft[found][np.arange(len(y)), y].mean())},
              'val_reference_only': {'people': len(val_target), 'found': int(val_found.sum()),
                                     'misses_as_errors': class_scores(val_target, full(val_found, val_soft.argmax(1)), FOUR),
                                     'found_only': class_scores(val_target[val_found], val_soft.argmax(1), FOUR)},
              'classes': names, 'note': 'Out-of-fold soft targets for training people the pose model found. Nothing is chosen from the validation score.'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, target=target, found=found, probabilities=soft, threshold=THRESHOLD)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ('train', 'val_reference_only')}, indent=1)[:1500])


if __name__ == '__main__': main()
