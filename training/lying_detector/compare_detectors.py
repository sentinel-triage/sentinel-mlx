"""Fine-tuned detector against the current one on test, from the saved per-person outcomes."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head'), str(ROOT/'training'/'external_validation')]
from evaluate_c2a import recall_gain

BASELINES = ['U40', 'R30']
FPDS_POSTURE = ROOT/'research'/'external-validation'/'fpds-test-options.json'
POLAR_POSTURE = {'U40': ROOT/'research'/'posture-head'/'detected-test.json', 'R30': ROOT/'research'/'lying-detection'/'detected-test-R30.json'}
RATES = ['boxes_per_image', 'images_with_a_box']


def spread(values):
    values = [float(v) for v in values]
    return {'mean': float(np.mean(values)), 'sd': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 'per_seed': values}


def check_aligned(reference, other):
    for key in ('names', 'images', 'groups'):
        if not np.array_equal(reference[key], other[key]):
            raise ValueError(f'Outcomes disagree on {key}')


def paired_recall(current, tuned, option):
    """Recall per group for each fine-tuned seed, and their mean minus the current detector's U40 and R30."""
    for run in tuned:
        check_aligned(current, run)
    found = np.stack([run[f'found_{option}'] for run in tuned]).astype(float)
    mean, images, groups = found.mean(0), current['images'], current['groups']
    result = {}
    for group in dict.fromkeys(groups.tolist()):
        mask = groups == group
        result[group] = {'people': int(mask.sum()), 'fine_tuned': spread(found[:, mask].mean(1)),
                         **{base: float(current[f'found_{base}'][mask].mean()) for base in BASELINES},
                         **{f'fine_tuned - {base}': recall_gain(current[f'found_{base}'].astype(float), mean, images, mask) for base in BASELINES}}
    return result


def head_scores(report):
    """Mean over the posture head seeds of macro F1 and lying F1, misses counted as errors."""
    heads = report['heads'].values()
    return {'head_macro_f1': float(np.mean([h['macro_f1_missed_as_errors'] for h in heads])),
            'head_lying_f1': float(np.mean([h['per_class']['lying']['f1'] for h in heads]))}


def fpds_measures(seeds, option, current):
    detection, posture = [s['detection'][option] for s in seeds], [s['posture'][f'detector_boxes_{option}'] for s in seeds]
    known = json.loads(FPDS_POSTURE.read_text())['posture']
    models = ['head', 'crop', 'aspect_rule']
    return {'fine_tuned': {'unmatched_boxes_per_image': spread(d['unmatched_boxes_per_image'] for d in detection),
                           'boxes_on_images_without_people': spread(d['boxes_on_images_without_people'] for d in detection),
                           **{f'{m}_f1': spread(p[m]['f1'] for p in posture) for m in models}},
            **{base: {'unmatched_boxes_per_image': current['detection'][base]['unmatched_boxes_per_image'],
                      'boxes_on_images_without_people': current['detection'][base]['boxes_on_images_without_people'],
                      **{f'{m}_f1': known[f'detector_boxes_{base}'][m]['f1'] for m in models}} for base in BASELINES}}


def polar_measures(seeds, postures, option, current):
    scores = [head_scores(p) for p in postures]
    known = {base: head_scores(json.loads(path.read_text())) for base, path in POLAR_POSTURE.items()}
    return {'fine_tuned': {'unmatched_per_image': spread(s['options'][option]['unmatched_per_image'] for s in seeds),
                           **{k: spread(s[k] for s in scores) for k in scores[0]}},
            **{base: {'unmatched_per_image': current['options'][base]['unmatched_per_image'], **known[base]} for base in BASELINES}}


def aider_measures(seeds, option, current):
    def rates(rows):
        return {k: spread(r[k] for r in rows) for k in RATES}
    return {'fine_tuned': {'all_scenes': rates([s['all_scenes'][option] for s in seeds]),
                           'by_scene': {scene: rates([s['by_scene'][scene][option] for s in seeds]) for scene in sorted(seeds[0]['by_scene'])}},
            **{base: {'all_scenes': current['all_scenes'][base], 'by_scene': {scene: v[base] for scene, v in current['by_scene'].items()}} for base in BASELINES}}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--folder', type=Path, required=True); p.add_argument('--outcomes', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, required=True); p.add_argument('--option', required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()

    def report(name):
        return json.loads((a.folder/name).read_text())

    def seeds(suffix):
        return [report(f'seed{s}-{suffix}.json') for s in a.seeds]

    def outcomes(name):
        return dict(np.load(a.outcomes/f'{name}.npz'))
    result = {'option': a.option, 'seeds': a.seeds,
              'recall': {data: paired_recall(outcomes(f'current-{data}'), [outcomes(f'seed{s}-{data}') for s in a.seeds], a.option) for data in ('fpds', 'polar')},
              'fpds': fpds_measures(seeds('fpds'), a.option, report('current-fpds.json')),
              'polar': polar_measures(seeds('polar'), seeds('polar-posture'), a.option, report('current-polar.json')),
              'aider': aider_measures(seeds('aider'), a.option, report('current-aider.json')),
              'note': 'fine_tuned is the mean of the detector seeds; differences use that mean per person, with an image bootstrap over the same people for both detectors.'}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
