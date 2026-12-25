"""Selected teacher variant against the existing head, paired by image with the same resamples."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head'), str(ROOT/'training'/'external_validation')]
from evaluate_fpds import fallen_scores

CLASSES = ['lying', 'sitting', 'standing', 'other']
RESAMPLES, SEED = 2000, 2026


def class_f1(target, predicted):
    """Four-class F1 per class; -1 marks a missed person, an error for that person's class only."""
    scores = []
    for c in range(len(CLASSES)):
        hits = int(((target == c) & (predicted == c)).sum())
        precision, recall = hits/max(int((predicted == c).sum()), 1), hits/max(int((target == c).sum()), 1)
        scores.append(2*precision*recall/max(precision+recall, 1e-12))
    return np.array(scores)


def paired(score, first, second, groups, resamples=RESAMPLES, seed=SEED):
    """score(rows, index) averages over seeds; first and second hold one row of predictions per seed."""
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(resamples):
        index = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        differences.append(score(first, index)-score(second, index))
    everyone = np.arange(len(groups))
    return {'teacher': score(first, everyone), 'existing': score(second, everyone), 'difference': score(first, everyone)-score(second, everyone),
            'interval_95': np.quantile(differences, [.025, .975]).tolist(), 'each_seed_teacher': [score(first[i:i+1], everyone) for i in range(len(first))],
            'each_seed_existing': [score(second[i:i+1], everyone) for i in range(len(second))]}


def polar_section(target, teacher, existing):
    groups = np.arange(len(target))
    macro = lambda rows, index: float(np.mean([class_f1(target[index], row[index]).mean() for row in rows]))
    per_class = lambda rows: dict(zip(CLASSES, np.mean([class_f1(target, row) for row in rows], axis=0).tolist()))
    return {'people': len(target), 'macro_f1': paired(macro, teacher, existing, groups), 'per_class_f1_teacher': per_class(teacher), 'per_class_f1_existing': per_class(existing)}


def fpds_section(fallen, images, teacher, existing):
    f1 = lambda rows, index: float(np.mean([fallen_scores(fallen[index], row[index])['f1'] for row in rows]))
    mean = lambda rows: {k: float(np.mean([fallen_scores(fallen, row)[k] for row in rows])) for k in ('fallen_recall', 'lying_precision')}
    return {'fallen_f1': paired(f1, teacher, existing, images), 'teacher': mean(teacher), 'existing': mean(existing)}


def annotated_rows(folders, split):
    data = [np.load(folder/f'{split}.npz') for folder in folders]
    if len({d['target'].tobytes() for d in data}) != 1:
        raise ValueError('Runs were not evaluated on the same people')
    return data[0]['target'], np.stack([d['probabilities'].argmax(1) for d in data])


def same(first, second, keys):
    for key in keys:
        if not np.array_equal(first[key], second[key]):
            raise ValueError(f'The two evaluations disagree on {key}')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--split', choices=['val', 'test'], required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--teacher-runs', type=Path, nargs='+'); p.add_argument('--existing-runs', type=Path, nargs='+')
    p.add_argument('--polar-detected', type=Path, nargs=2, metavar=('TEACHER', 'EXISTING')); p.add_argument('--fpds', type=Path, nargs=2, metavar=('TEACHER', 'EXISTING'))
    p.add_argument('--selection', type=Path)
    a = p.parse_args()
    report = {'split': a.split, 'selected': json.loads(a.selection.read_text())['selected'] if a.selection else None,
              'statistic': 'mean over seeds of the teacher variant minus the mean of the existing head; paired bootstrap over images, 2,000 resamples, seed 2026'}
    if a.teacher_runs:
        target, teacher = annotated_rows(a.teacher_runs, a.split)
        target_existing, existing = annotated_rows(a.existing_runs, a.split)
        same({'t': target}, {'t': target_existing}, ['t'])
        report['polar_annotated'] = polar_section(target, teacher, existing)
    if a.polar_detected:
        t, e = np.load(a.polar_detected[0]), np.load(a.polar_detected[1])
        same(t, e, ['names', 'target', 'found'])
        report['polar_detected_U40'] = {'detection_recall': float(t['found'].mean()), **polar_section(t['target'], t['heads'], e['heads'])}
    if a.fpds:
        t, e = np.load(a.fpds[0]), np.load(a.fpds[1])
        same(t, e, ['names', 'images', 'fallen', 'found_U40'])
        report['fpds'] = {'people': len(t['fallen']), 'fallen': int(t['fallen'].sum()),
                          'annotated': fpds_section(t['fallen'], t['images'], t['head_annotated'], e['head_annotated']),
                          'U40': fpds_section(t['fallen'], t['images'], t['head_U40'], e['head_U40'])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1)[:3000])


if __name__ == '__main__': main()
