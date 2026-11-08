"""Freeze one fine-tuned detector and threshold from validation only. Test is not read here."""
import argparse
import json
from pathlib import Path

OPTIONS = {'U40': .40, 'U30': .30, 'U25': .25, 'U20': .20, 'U15': .15, 'U10': .10}
MAX_ADDED_UNMATCHED = .20
MAX_RECALL_LOSS = .005
TIE = .01
OTHER_POLAR = ['sitting', 'standing', 'other']


def measures(polar, fpds):
    """polar is a score_options entry and fpds an evaluate_fpds entry for one option."""
    return {'lying': polar['recall']['lying'], 'fallen': fpds['fallen_recall'],
            'others': {**{c: polar['recall'][c] for c in OTHER_POLAR}, 'not_fallen': fpds['not_fallen_recall']},
            'unmatched': {'polar': polar['unmatched_per_image'], 'fpds': fpds['unmatched_boxes_per_image']}}


def score(row):
    return (row['fallen']+row['lying'])/2


def passes(row, base):
    extra = max(row['unmatched'][d]-base['unmatched'][d] for d in base['unmatched'])
    loss = max(base['others'][g]-row['others'][g] for g in base['others'])
    return extra <= MAX_ADDED_UNMATCHED and loss <= MAX_RECALL_LOSS


def preference(row):
    return (row['scope'] != 'head', row['data'] != 'polar', -row['threshold'])


def choose(rows, base):
    """rows are candidate-threshold measures. Returns the chosen row, or None."""
    passing = [r for r in rows if passes(r, base)]
    if not passing:
        return None
    best = max(score(r) for r in passing)
    return min((r for r in passing if best-score(r) <= TIE), key=preference)


def needs_stage_two(rows, base, reference):
    """True unless a passing head-only candidate gets at least halfway from U40 to R30."""
    halfway = (score(base)+score(reference))/2
    heads = [score(r) for r in rows if r['scope'] == 'head' and passes(r, base)]
    return not heads or max(heads) < halfway, halfway


def main():
    p = argparse.ArgumentParser(); p.add_argument('--candidates', nargs='+', required=True); p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--baseline-polar', type=Path, required=True); p.add_argument('--baseline-fpds', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    polar = json.loads(a.baseline_polar.read_text())['validation']['options']; fpds = json.loads(a.baseline_fpds.read_text())['detection']
    base, reference = measures(polar['U40'], fpds['U40']), measures(polar['R30'], fpds['R30'])
    rows = []
    for name in a.candidates:
        scope, data = name.split('-', 1)
        polar_report = json.loads((a.folder/f'{name}-polar.json').read_text())['options']; fpds_report = json.loads((a.folder/f'{name}-fpds.json').read_text())['detection']
        for option, threshold in OPTIONS.items():
            rows.append({'candidate': name, 'option': option, 'threshold': threshold, 'scope': scope, 'data': data, **measures(polar_report[option], fpds_report[option])})
    for row in rows:
        row |= {'score': score(row), 'passes_gates': passes(row, base)}
    chosen = choose(rows, base)
    stage_two, halfway = needs_stage_two(rows, base, reference)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({'status': 'frozen on validation before test was read', 'selected': chosen, 'stage_two_needed': stage_two, 'halfway_score': halfway,
                                 'u40': base | {'score': score(base)}, 'r30': reference | {'score': score(reference)}, 'candidates': rows}, indent=2))
    print('selected', None if chosen is None else (chosen['candidate'], chosen['option'], round(100*chosen['score'], 1)), 'stage two needed', stage_two, 'halfway', round(100*halfway, 1), 'U40', round(100*score(base), 1), 'R30', round(100*score(reference), 1))
    for row in rows:
        print(row['candidate'], row['option'], f"score {100*row['score']:.1f} fallen {100*row['fallen']:.1f} lying {100*row['lying']:.1f} not_fallen {100*row['others']['not_fallen']:.1f}", {k: round(100*v, 1) for k, v in row['others'].items() if k != 'not_fallen'}, {k: round(v, 3) for k, v in row['unmatched'].items()}, 'PASS' if row['passes_gates'] else 'fail')


if __name__ == '__main__': main()
