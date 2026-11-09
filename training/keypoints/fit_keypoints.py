"""Check the refit against the manuscript on POLAR, then fit the classifiers used outside POLAR."""
import argparse
import json
from pathlib import Path
import sys
import warnings
import zipfile
import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'training'/'keypoints')]
from pose_features import (LYING, SITTING, STANDING, THRESHOLDS, aspect_predictions, class_scores, features, fit_lr, fit_mlp, group_rows, matched_rows,
                           polar_test_people, rule_predictions)

CV_SEED, MLP_SEEDS = 20261016, [42, 43, 44, 45, 46]
THREE = {'lying': LYING, 'sitting': SITTING, 'standing': STANDING}
FOUR = THREE | {'other': 3}
MANUSCRIPT_MLP_INTERVAL = (.838, .867)


def full(found, values):
    predicted = np.full(len(found), -1)
    predicted[found] = values
    return predicted


def cross_validated(target, found, chosen):
    """The manuscript's design: 5 folds over matched people, pooled out-of-fold predictions."""
    x, y = features(chosen[found]), target[found]
    mlp, lr = np.zeros(len(y), dtype=int), np.zeros(len(y), dtype=int)
    iterations = []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=CV_SEED).split(x, y):
        model = fit_mlp(x[train], y[train], CV_SEED)
        mlp[test], lr[test] = model.predict(x[test]), fit_lr(x[train], y[train]).predict(x[test])
        iterations.append(int(model[-1].n_iter_))
    return {'mlp': full(found, mlp), 'lr': full(found, lr), 'rule': full(found, rule_predictions(chosen[found])),
            'aspect_rule': full(found, aspect_predictions(chosen[found]))}, iterations


def lookup(cache):
    names = [str(n) for n in cache['names']]
    return dict(zip(names, group_rows(cache['detections'], len(names))))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--cache', type=Path, required=True); p.add_argument('--polar-zip', type=Path, required=True)
    p.add_argument('--polar-data', type=Path, required=True); p.add_argument('--models', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    warnings.simplefilter('error', ConvergenceWarning)
    rows = lookup(np.load(a.cache))
    report = {'cross_validation_on_polar_test': {}, 'held_out_polar_test': {}, 'fit': {}}

    people = [q for q in polar_test_people(zipfile.ZipFile(a.polar_zip), a.polar_data) if q['class_id'] in THREE.values()]
    target, boxes = np.array([q['class_id'] for q in people]), [q['box'] for q in people]
    per_person = [rows[q['source_image']] for q in people]
    for name, threshold in THRESHOLDS.items():
        found, chosen = matched_rows(boxes, per_person, threshold)
        predicted, iterations = cross_validated(target, found, chosen)
        report['cross_validation_on_polar_test'][name] = {'people': len(people), 'unmatched': int((~found).sum()), 'mlp_iterations': iterations,
                                                          **{k: class_scores(target, v, THREE) for k, v in predicted.items()}}
    macro = report['cross_validation_on_polar_test']['0.40']['mlp']['macro_f1']
    report['reproduction'] = {'mlp_macro_f1_at_0.40': macro, 'manuscript_interval': MANUSCRIPT_MLP_INTERVAL,
                              'passes': bool(MANUSCRIPT_MLP_INTERVAL[0] <= macro <= MANUSCRIPT_MLP_INTERVAL[1])}

    samples = json.loads((a.polar_data/'manifest.json').read_text())['samples']
    split = {s: [r for r in samples if r['split'] == s] for s in ('train', 'test')}
    models = {}
    for name, threshold in THRESHOLDS.items():
        found, chosen = matched_rows([r['box'] for r in split['train']], [rows[r['source_image']] for r in split['train']], threshold)
        y = np.array([r['class_id'] for r in split['train']])[found]
        x = features(chosen[found])
        mlps = [fit_mlp(x, y, seed) for seed in MLP_SEEDS]
        models[name] = {'mlp': mlps, 'lr': fit_lr(x, y)}
        report['fit'][name] = {'people': len(found), 'found': int(found.sum()), 'mlp_iterations': [int(m[-1].n_iter_) for m in mlps]}

        target = np.array([r['class_id'] for r in split['test']])
        found, chosen = matched_rows([r['box'] for r in split['test']], [rows[r['source_image']] for r in split['test']], threshold)
        x = features(chosen[found])
        each = [class_scores(target, full(found, m.predict(x)), FOUR) for m in mlps]
        summary = {'macro_f1_mean': float(np.mean([e['macro_f1'] for e in each])), 'macro_f1_sd': float(np.std([e['macro_f1'] for e in each], ddof=1)),
                   'lying_f1_mean': float(np.mean([e['per_class']['lying']['f1'] for e in each])),
                   'lying_recall_mean': float(np.mean([e['per_class']['lying']['recall'] for e in each]))}
        report['held_out_polar_test'][name] = {'people': len(target), 'found': int(found.sum()), 'mlp': summary,
                                               'lr': class_scores(target, full(found, models[name]['lr'].predict(x)), FOUR),
                                               'aspect_rule': class_scores(target, full(found, aspect_predictions(chosen[found])), FOUR)}
    a.models.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, a.models)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report['reproduction']['passes']:
        raise SystemExit('The refit does not reproduce the manuscript. Stop before E-FPDS test.')


if __name__ == '__main__': main()
